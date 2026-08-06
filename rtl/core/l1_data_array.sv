// l1_data_array — the L1 data cache's array and its shared, beat-serialized
// lane<->line port (spec §5.2.1 *Write port*, §5.3 *Read hit*, §5.3.1 *Port
// model*, §5.2's per-byte highest-lane store rule). One physical resource
// carries the storage AND every crossing between a warp's 32 lanes and a
// 128-byte cache line:
//
//   GATHER     (line -> lane)  hit extraction and secondary-load drain. Each
//                              active lane names an arbitrary byte of the
//                              resident line and receives a sized,
//                              sign/zero-extended word.
//   SCATTER    (lane -> line)  the store-side compose. The beat's lanes are
//                              merged into one {word data, byte enable} pair
//                              per bank and written STRAIGHT INTO THE ARRAY —
//                              there is no read-modify-write and no line
//                              register.
//   FILL       (line install + line -> lane)  a whole line arrives from an
//                              MSHR's fill register: it installs in one
//                              full-byte-enable array write at grant, and the
//                              waiting lanes are extracted from the presented
//                              payload over the beat run.
//   LINE_READ  (line -> result) the whole line, unshaped. This is the
//                              write-through staging read (§5.3.2): the
//                              composed line a store must push to the write
//                              buffer is read back out of the array, since the
//                              array — not a fabric register — is where the
//                              compose landed.
//
// Sim mirror: the timing model's `line_port_beat_lanes` datapath in `L1Cache`
// (sim/src/timing/cache.cpp — `line_port_free()`, `grant_line_port_gather()`,
// `grant_line_port_scatter()`, `advance_line_port()`) plus the data array the
// data-free timing model does not carry at all. The sim is the cycle authority
// for occupancy and grant priority; this unit owns the routing and the storage
// the sim does not model (the sim carries lane masks only — byte offsets are,
// per §5.2, an RTL detail).
//
// ARBITRATION LIVES ABOVE. §5.3.1's FILL > secondary drain > HIT priority is
// the cache controller's, not this unit's: here there is exactly one command
// port, one operation in flight, and a combinational `cmd_stall` that says
// whether the next one can start.
//
// ---------------------------------------------------------------------
// PORT SERIALIZATION — WHY READ-DURING-WRITE IS UNREACHABLE
//
// `prim_ram_sdp_be`'s mixed-port read-during-write is DONT_CARE: a read
// accepted on the same edge as a write to the same row returns an UNDEFINED
// line. This unit does not avoid that case statistically or by comparing rows;
// it makes `rd_en` and `wr_en` MUTUALLY EXCLUSIVE IN EVERY CYCLE, so the case
// has no representation at all. Three facts compose into that guarantee:
//
//   1. THE ARRAY IS READ ONLY ON A GRANT CYCLE. `rd_en` is `grant` AND'd with
//      "this command reads" (GATHER, LINE_READ). The line lands on the array's
//      registered output one cycle later, in time for beat 0, and the wrapper's
//      documented hold (`rd_en` low updates nothing) keeps it stable for the
//      whole beat run. No beat ever re-reads.
//   2. THE ARRAY IS WRITTEN ON A GRANT CYCLE (a FILL's whole-line install, full
//      byte enables, straight off the command register) OR ON A SCATTER'S BEAT
//      CYCLES (the composed partial line). Nothing else writes.
//   3. THE GRANT RULE REFUSES THE OVERLAP. `cmd_stall` is asserted — beyond the
//      ordinary busy condition — whenever a scatter's beat writes are running
//      and the presented command would touch either array port on its grant
//      cycle. Since a scatter's own beats can only collide with a grant on the
//      FINAL beat (the regrant point), this costs at most ONE cycle, and only
//      on a store -> non-store handoff.
//
// Formally: `rd_en` implies `grant`, which implies `!cmd_stall`, which (for a
// reading command) implies no scatter beat is writing, and a FILL install
// cannot coincide with a read because one command port cannot present two
// commands. Both ports are therefore never simultaneously enabled, for any pair
// of rows — a stronger statement than "never the same row", and one that needs
// no address comparator in the stall cone.
//
// THE SAME RULE IS THE WRITE-BEFORE-READ ORDER. A fill installs at its grant
// edge and a scatter's last byte lands at its final beat edge; the earliest a
// following read can be accepted is the next grant, which the rule places
// strictly after both. A gather issued behind a fill or a store therefore sees
// the installed/updated line, which is what §5.4's same-line read-after-write
// guarantee needs from the array.
//
// ---------------------------------------------------------------------
// THE FIXED BEAT SEQUENCER AND ITS TWO PIPELINE STAGES
//
// BEATS = LANES / BEAT_LANES. A granted operation occupies the port for exactly
// BEATS beats REGARDLESS OF LANE POPULATION — a one-lane secondary drain costs
// what a 32-lane extraction costs. There is no early exit and no
// population-dependent control. Beat g serves the LANE SLICE
// g*BEAT_LANES .. g*BEAT_LANES+BEAT_LANES-1, so the lane group a beat carries
// is hardwired, not selected.
//
// The beat pipeline is TWO stages deep, and the split is what lets the wide
// operand record coexist with the routing fabric:
//
//   SELECT  A BEATS:1 mux over the operand record extracts the next beat's lane
//           group — BEAT_LANES offsets, active bits and store words — and lands
//           it in the narrow BEAT-GROUP RANK. Its cone is record flops -> one
//           mux level -> rank flops, and nothing else.
//   FABRIC  The gather cone and the store compose launch from the BEAT-GROUP
//           RANK, so the select's fan-out (one beat index steering ~1,300 mux
//           cells) is not in series with the word decode, the routing and the
//           byte shaping.
//
// THE SELECT STAGE RUNS ONE BEAT AHEAD OF THE FABRIC, and beat 0 costs it
// nothing: beat 0's lane group is the LOW, CONSTANT slice of the command, so at
// grant the rank is loaded straight off the command wires with no mux at all.
// The select stage then produces beats 1..BEATS-1 while the fabric works on
// beats 0..BEATS-2. That is what keeps the added rank off the operation's
// latency.
//
// Regrant is legal on the cycle the FINAL FABRIC beat runs (`cmd_stall` drops
// there, subject only to the write-turnaround rule above), so a stream of
// operations sustains one per BEATS cycles with no bubble. Every structure the
// retiring operation still needs on that cycle — the beat-group rank, the array
// read output, the operand record — is read combinationally during it and
// re-loaded at its edge, which is what makes the overlap free.
//
// TIMING RELATIVE TO THE SIM. `out_valid_q` is asserted BEATS + 1 cycles after
// the grant cycle, where the timing model's apply lands BEATS cycles after it.
// PER-OPERATION THROUGHPUT MATCHES (one operation per BEATS cycles) except for
// the one-cycle store -> non-store turnaround above, which the timing model
// does not have at all; LATENCY IS ONE CYCLE LONGER. Both divergences are
// registered rather than absorbed silently: the command carries a full line,
// 32 lane words and 32 byte offsets, and routing all three into a 32:1 select
// fabric in the producer's own cycle would put the producer's address path and
// this fabric in one period. Separately, the STORE PATH AS A WHOLE costs more
// port grants than the sim charges: the sim queues the write-through at the
// scatter's own final beat, while here the composed line lives in the array
// and its write-through staging is a second grant (LINE_READ) — an open
// cache-controller question (charge it in the sim, or add a byte-enabled
// partial-line external write), flagged in the §5.3.2 RTL note and not decided
// in this unit.
//
// ---------------------------------------------------------------------
// WHAT IS ONE COPY AND WHAT IS PER-DIRECTION
//
// The probe-P11 calibration (`resources/fpga_resource_budget.md`) prices an
// arbitrary 32-lane x 32-word crossbar at ~11 K ALUT PER DIRECTION, so what the
// two directions share is the design's central question. Shared, one copy for
// both:
//
//   - THE ARRAY ITSELF (`l1_bank_array`, LINE_WORDS byte-enabled banks). The
//     single assembly point: the extraction source for a gather and the compose
//     target for a scatter are the same physical storage. Composing IN the
//     array is what removes the line-wide assembly register and its
//     one-mux-level feedback loop from the fabric entirely — the accumulation a
//     multi-beat store needs is the M10K's own read-modify-nothing write.
//   - THE RESULT RANK (`out_data_q`, LANES*WORD_W = LINE_WORDS*WORD_W bits). A
//     gather's per-lane words and a line read's raw words leave through one
//     register, selected per word by operation. Because LANES == LINE_WORDS and
//     beat b owns lanes AND words b*BEAT_LANES .. +BEAT_LANES-1, each rank slot
//     has exactly two constant-indexed sources — a 2:1 mux, not a second
//     select network.
//   - THE OPERAND RECORD — the 32 byte offsets, the 1,024-bit command payload,
//     the lane mask, the row and the tag — latched once at grant. The payload
//     port is overloaded by design: per-lane store words for a SCATTER, the
//     whole line for a FILL. Both are 1,024 bits and both are sliced by the
//     same SELECT stage, so the overload costs one 1,024-bit register instead
//     of two.
//   - THE SELECT STAGE and THE BEAT-GROUP RANK: one mux and one narrow register
//     serve every operation, and the operation, size and signedness travel in
//     the rank alongside the lane group they describe.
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
//   - THE GATHER CONE: BEAT_LANES 32-way AND-OR selects of WORD_W bits, plus a
//     per-lane byte rotate and size/sign extend.
//   - THE STORE COMPOSE: LINE_WORDS*WORD_BYTES byte-wide BEAT_LANES-way
//     priority selects, plus a per-lane byte placement and enable generation.
//     A beat's BEAT_LANES lanes can still name arbitrary bytes of the line, so
//     this network keeps its full width; what compose-in-array removes is its
//     feedback arm (each byte's "no writer" case is now a cleared enable rather
//     than a re-circulated register byte) and the line-wide register and
//     byte-enable accumulator behind it.
//
// These two are NOT profitably merged. Folding them onto a shared crosspoint
// array — one AND-OR cell per (lane, word) pair with a direction mux on its
// source — replaces two select trees of different radix (32:1 read, 8:1 write)
// with 256 two-input muxes of WORD_W bits feeding two OR trees, which is
// strictly more logic than building each tree separately.
//
// ---------------------------------------------------------------------
// SUB-WORD HANDLING LIVES HERE
//
// Per-lane byte rotate + sign/zero extension (gather) and byte placement +
// enable generation (store) are part of THIS unit, not of a lane-side load or
// store unit. Two reasons, one architectural and one physical:
//
//   - §5.2.1 puts the per-lane byte offset on the line request and §5.3's read
//     hit extracts "the bytes for each lane ... using per-lane byte offsets
//     within the line". The offset is a property of the line crossing.
//   - Beat serialization is exactly what makes it cheap: the rotate/extend
//     population is BEAT_LANES, not LANES. On the lane side it would be 32
//     copies of each; here it is 8, reused every beat.
//
// The access SIZE and SIGNEDNESS are operation-uniform (one warp instruction
// has one opcode), so they are single ports rather than per-lane fields. Every
// access lies inside one 128-byte line (§5.1, enforced by the natural-alignment
// rule of §2.1), so no lane's bytes can straddle the line and no cross-line
// path exists here.
//
// ---------------------------------------------------------------------
// THE STORE WINNER RULE: PER BYTE, HIGHEST-INDEXED LANE
//
// When several lanes of one beat name overlapping bytes, the byte is written by
// the HIGHEST-INDEXED lane among them (spec §5.2). Resolution is per BYTE
// rather than per word: two lanes storing bytes to different bytes of one word
// must BOTH land, which a per-word winner would break, and the datapath is
// byte-granular anyway, so the finer rule costs only the priority term.
//
// The rule extends across beats for free: beats run in ascending lane-slice
// order and each is its own array write, so a later beat's byte enable
// overwrites an earlier beat's byte in the M10K. Highest-lane-wins therefore
// holds over the whole warp, which is the order the functional model applies a
// warp's stores in.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them)
//
//   - `cmd_valid_q` is presented only when `cmd_stall` is low, and is low while
//     `rst_n` is low (the array has no reset; a write during reset would land).
//   - Every active lane's byte offset addresses a naturally-aligned access of
//     `cmd_size_q` (§2.1), so a half-word offset has bit 0 clear and a word
//     offset has bits 1:0 clear.
//   - `cmd_row_q` is the direct-mapped set index of the line the operation
//     addresses; residency and tag matching are the cache controller's.
//   - `cmd_payload_q` carries per-lane store words for a SCATTER and the whole
//     fill line for a FILL; it is ignored for a GATHER or a LINE_READ.
//   - Inactive lanes (§2.6) contribute nothing in either direction; their
//     offsets and payload words are don't-care.
//
// `butterfly_net` (rtl/common/) is NOT reusable here and the shapes are not
// close: it routes 2**STAGES positions under GLOBAL per-stage controls, so its
// realizable family is XOR permutations and broadcast/merge collapses over a
// square position set. This unit needs BEAT_LANES lanes each selecting an
// ARBITRARY one of LINE_WORDS words — per-lane controls over a rectangular
// 8 x 32 mapping, which is outside that family in both respects.
module l1_data_array #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES      = 32,
    // Lanes carried per beat. Must divide LANES; BEATS = LANES / BEAT_LANES.
    // Mirrors the sim's `line_port_beat_lanes` (default 8).
    parameter int unsigned BEAT_LANES = 8,
    // Cache lines (direct-mapped sets). 256 x 128 B = spec §5.3's 32 KB.
    parameter int unsigned LINES      = 256,
    // Words per cache line. LINE_WORDS * WORD_W / 8 is the line size in bytes.
    parameter int unsigned LINE_WORDS = 32,
    parameter int unsigned WORD_W     = 32,
    // Opaque per-operation tag: warp id + gather-buffer slot for an extraction,
    // the MSHR index or line address for an install. Carried through untouched.
    parameter int unsigned TAG_W      = 16
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // Command in (REGISTERED forward: the cache controller's flop outputs).
    // Accepted on any cycle `cmd_stall` is low; one command occupies the port
    // for LANES / BEAT_LANES beats.
    input  logic                                             cmd_valid_q,
    // Operation, one of OP_GATHER / OP_SCATTER / OP_FILL / OP_LINE_READ.
    input  logic [1:0]                                       cmd_op_q,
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
    // Command payload: per-lane store words (SCATTER) or the whole fill line
    // (FILL). Word w occupies bits [w*WORD_W +: WORD_W] under both readings.
    input  logic [LANES*WORD_W-1:0]                          cmd_payload_q,
    input  logic [TAG_W-1:0]                                 cmd_tag_q,

    // Result out (REGISTERED forward). Valid for one cycle, BEATS + 1 cycles
    // after the grant cycle.
    output logic                                             out_valid_q,
    output logic [1:0]                                       out_op_q,
    // GATHER/FILL: word l is lane l's extracted value. LINE_READ: word w is
    // line word w. SCATTER: unspecified — the store's result is the array.
    output logic [LANES*WORD_W-1:0]                          out_data_q,
    // The operation's lane mask, echoed: which gather slots are populated.
    output logic [LANES-1:0]                                 out_mask_q,
    output logic [TAG_W-1:0]                                 out_tag_q,

    // Backward control (COMBINATIONAL: driven by this unit, read by the cache
    // controller the same cycle). Asserted = the PRESENTED command cannot be
    // granted this cycle. It is a function of `cmd_op_q` (the write-turnaround
    // term refuses only non-scatter commands, so a scatter may be granted on a
    // cycle a non-scatter would be refused) — the controller must not derive
    // `cmd_op_q` combinationally from `cmd_stall`, which would loop.
    output logic                                             cmd_stall
);

    localparam int unsigned BEATS      = LANES / BEAT_LANES;
    localparam int unsigned WORD_BYTES = WORD_W / 8;
    localparam int unsigned LINE_BYTES = LINE_WORDS * WORD_BYTES;
    localparam int unsigned LINE_BITS  = LINE_WORDS * WORD_W;
    localparam int unsigned OFF_W      = $clog2(LINE_BYTES);
    localparam int unsigned BSEL_W     = $clog2(WORD_BYTES);
    localparam int unsigned ROW_W      = $clog2(LINES);

    // Beat-group widths: the narrow rank the fabric launches from.
    localparam int unsigned GRP_OFF_W  = BEAT_LANES * OFF_W;
    localparam int unsigned GRP_DATA_W = BEAT_LANES * WORD_W;

    localparam logic [1:0] OP_GATHER    = 2'd0;
    localparam logic [1:0] OP_SCATTER   = 2'd1;
    localparam logic [1:0] OP_FILL      = 2'd2;
    localparam logic [1:0] OP_LINE_READ = 2'd3;
    localparam logic [1:0] SZ_BYTE      = 2'd0;
    localparam logic [1:0] SZ_HALF      = 2'd1;

    // Beat 0 as a one-hot. Legal at BEATS == 1: a zero replication inside a
    // concatenation with another operand.
    localparam logic [BEATS-1:0] BEAT0_OH = {{(BEATS-1){1'b0}}, 1'b1};

    // All byte lanes of a line, for a fill's whole-line install.
    localparam logic [LINE_BYTES-1:0] BE_ALL = {LINE_BYTES{1'b1}};

    // Elaboration guards. Static-assert idiom (as in butterfly_net): an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME and costs nothing when it holds.
    localparam int BAD_BEAT_SPLIT = ((LANES % BEAT_LANES) != 0) ? 1 : 0;
    localparam int BAD_RESULT_FIT = (LANES != LINE_WORDS) ? 1 : 0;
    localparam int BAD_WORD_WIDTH = (WORD_W != 32) ? 1 : 0;
    localparam int BAD_LINE_COUNT = ((1 << $clog2(LINES)) != LINES) ? 1 : 0;
    generate
    if (BAD_BEAT_SPLIT != 0) begin : g_beat_split_guard
        l1_data_array_beat_lanes_must_divide_lanes u_static_assert ();
    end
    if (BAD_RESULT_FIT != 0) begin : g_result_fit_guard
        l1_data_array_lanes_must_equal_line_words u_static_assert ();
    end
    if (BAD_WORD_WIDTH != 0) begin : g_word_width_guard
        l1_data_array_word_width_must_be_32 u_static_assert ();
    end
    if (BAD_LINE_COUNT != 0) begin : g_line_count_guard
        l1_data_array_lines_must_be_a_power_of_two u_static_assert ();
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

    // Operation controls, captured at grant (see the rank below).
    logic [1:0] bg_op_q;
    logic       bg_fill_q;

    // The store compose is the only thing that writes the array on a beat
    // cycle; a command that would touch either array port on ITS grant cycle
    // must not land there (see PORT SERIALIZATION).
    logic array_wr_active;
    logic cmd_touches_port;
    logic cmd_port_conflict;

    assign bg_last           = bg_oh_q[BEATS-1];
    assign array_wr_active   = bg_valid_q && (bg_op_q == OP_SCATTER);
    assign cmd_touches_port  = (cmd_op_q != OP_SCATTER);
    assign cmd_port_conflict = array_wr_active && cmd_touches_port;

    // The port is blocking unless it is idle or running its last fabric beat;
    // a grant there overlaps with no bubble, and every structure the retiring
    // operation still needs is read before that edge. The one exception is the
    // write turnaround above.
    assign cmd_stall = (bg_valid_q && !bg_last) || cmd_port_conflict;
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
    // Loaded once at grant; read by the SELECT stage, by the array write
    // address, by a fill's extraction source and by the result rank's metadata
    // capture — all of which run before the edge that reloads it on a
    // back-to-back regrant.
    logic [LANES*OFF_W-1:0]  off_q;
    logic [LANES*WORD_W-1:0] payload_q;
    logic [LANES-1:0]        mask_q;
    logic [ROW_W-1:0]        row_q;
    logic [TAG_W-1:0]        tag_q;

    // no-reset: the operand record is read only while bg_valid_q (reset) is
    // set, and is loaded in full at every grant.
    always_ff @(posedge clk) begin
        if (grant) begin
            off_q     <= cmd_off_q;
            payload_q <= cmd_payload_q;
            mask_q    <= cmd_mask_q;
            row_q     <= cmd_row_q;
            tag_q     <= cmd_tag_q;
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
                sel_off  = off_q    [b*GRP_OFF_W  +: GRP_OFF_W];
                sel_act  = mask_q   [b*BEAT_LANES +: BEAT_LANES];
                sel_data = payload_q[b*GRP_DATA_W +: GRP_DATA_W];
            end
        end
    end

    // ---- the beat-group rank -----------------------------------------------
    // The live slice's offsets, active bits and store words, plus the operation
    // controls that steer them. Everything the fabric reads except the line
    // source itself.
    logic [GRP_OFF_W-1:0]  bg_off_q;
    logic [BEAT_LANES-1:0] bg_act_q;
    logic [GRP_DATA_W-1:0] bg_data_q;
    logic [1:0]            bg_size_q;
    logic                  bg_sgn_q;

    // no-reset: the rank is read only while bg_valid_q (reset) is set. The
    // controls are written at grant only — they describe the operation, not the
    // beat, so they hold for every beat of it. bg_fill_q is the line-source
    // select, given its own flop so its 1,024-cell fan-out launches from a
    // register the fitter can replicate rather than from a decode of bg_op_q.
    always_ff @(posedge clk) begin
        if (grant) begin
            bg_off_q  <= cmd_off_q    [0 +: GRP_OFF_W];
            bg_act_q  <= cmd_mask_q   [0 +: BEAT_LANES];
            bg_data_q <= cmd_payload_q[0 +: GRP_DATA_W];
            bg_op_q   <= cmd_op_q;
            bg_fill_q <= (cmd_op_q == OP_FILL);
            bg_size_q <= cmd_size_q;
            bg_sgn_q  <= cmd_signed_q;
        end else if (bg_valid_q) begin
            bg_off_q  <= sel_off;
            bg_act_q  <= sel_act;
            bg_data_q <= sel_data;
        end
    end

    // ---- the array and its line source -------------------------------------
    // A GATHER or LINE_READ reads the array on its grant cycle; the wrapper's
    // hold semantics keep `rd_line_q` stable for the whole beat run. A FILL
    // extracts from the payload it is installing instead: the install and the
    // extraction are one operation, and the array cannot answer a read of the
    // row it is writing on the same edge.
    logic                  rd_en;
    logic                  wr_en;
    logic [ROW_W-1:0]      wr_row;
    logic [LINE_BITS-1:0]  wr_data;
    logic [LINE_BYTES-1:0] wr_be;
    logic [LINE_BITS-1:0]  rd_line_q;
    logic [LINE_BITS-1:0]  line_src;
    logic                  fill_install;

    assign rd_en = grant && ((cmd_op_q == OP_GATHER) || (cmd_op_q == OP_LINE_READ));
    assign fill_install = grant && (cmd_op_q == OP_FILL);
    assign line_src = bg_fill_q ? payload_q : rd_line_q;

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

    // ---- shared word decode ------------------------------------------------
    // One 5-to-32 one-hot per beat lane, consumed as the gather's AND-OR select
    // and as the store compose's per-word hit term.
    logic [LINE_WORDS-1:0] sel_oh [BEAT_LANES];

    // ---- FABRIC stage: sub-word shaping + the two directions' lane halves ---
    logic [WORD_W-1:0]     gath_word [BEAT_LANES];
    logic [WORD_W-1:0]     gath_rot  [BEAT_LANES];
    logic [WORD_W-1:0]     gath_ext  [BEAT_LANES];
    logic [WORD_W-1:0]     sc_place  [BEAT_LANES];
    logic [WORD_BYTES-1:0] sc_be     [BEAT_LANES];

    logic [OFF_W-1:0]  g_off  [BEAT_LANES];
    logic [WORD_W-1:0] g_data [BEAT_LANES];

    genvar gl;
    generate
    for (gl = 0; gl < BEAT_LANES; gl++) begin : g_lane
        // Per-lane views of the rank. Pure slices — no logic.
        assign g_off[gl]  = bg_off_q [gl*OFF_W  +: OFF_W];
        assign g_data[gl] = bg_data_q[gl*WORD_W +: WORD_W];

        assign sel_oh[gl] = {{(LINE_WORDS-1){1'b0}}, 1'b1}
                                << g_off[gl][OFF_W-1:BSEL_W];

        // GATHER cone: a one-hot AND-OR over the whole line source, sharing the
        // decode above with the store compose.
        always_comb begin
            gath_word[gl] = '0;
            for (int unsigned w = 0; w < LINE_WORDS; w++) begin
                gath_word[gl] = gath_word[gl]
                    | ({WORD_W{sel_oh[gl][w]}} & line_src[w*WORD_W +: WORD_W]);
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

        // STORE sub-word: place the lane's bytes at their offset and name them.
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

    // ---- STORE COMPOSE -----------------------------------------------------
    // One BEAT_LANES-way priority select per line BYTE, terminating in the
    // array's write port. The last matching lane in the ascending sweep wins,
    // which is the highest-indexed lane of the beat; beats themselves run in
    // ascending lane order into the same row, so the rule holds across the
    // whole warp. A byte no lane names simply has its enable clear — there is
    // no re-circulated register byte and no read-modify-write.
    logic [LINE_BITS-1:0]  beat_data;
    logic [LINE_BYTES-1:0] beat_be;

    always_comb begin
        beat_data = '0;
        beat_be   = '0;
        for (int unsigned w = 0; w < LINE_WORDS; w++) begin
            for (int unsigned by = 0; by < WORD_BYTES; by++) begin
                for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                    if (bg_act_q[l] && sel_oh[l][w] && sc_be[l][by]) begin
                        beat_data[(w*WORD_BYTES + by)*8 +: 8] =
                            sc_place[l][by*8 +: 8];
                        beat_be[w*WORD_BYTES + by] = 1'b1;
                    end
                end
            end
        end
    end

    // ---- the array write port ----------------------------------------------
    // Two mutually exclusive writers (see PORT SERIALIZATION): a fill's
    // whole-line install on its own grant cycle, straight off the command
    // register with every byte enabled, and a store's per-beat compose.
    always_comb begin
        wr_en   = 1'b0;
        wr_row  = row_q;
        wr_data = beat_data;
        wr_be   = beat_be;
        if (fill_install) begin
            wr_en   = 1'b1;
            wr_row  = cmd_row_q;
            wr_data = cmd_payload_q;
            wr_be   = BE_ALL;
        end else if (array_wr_active) begin
            wr_en = 1'b1;
        end
    end

    // ---- the result rank ---------------------------------------------------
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
    // An extraction fills its slice of the rank each beat and is complete at
    // the final one; a line read captures the raw words of the same slice.
    // Because LANES == LINE_WORDS, slot (beat b, lane l) has exactly two
    // constant-indexed sources, so this is a 2:1 mux per rank word rather than
    // a second select network. A store writes nothing here: its result is the
    // array, and out_data_q is unspecified for it. Publication is the valid
    // pulse, so slots become visible atomically (§5.2.1).
    always_ff @(posedge clk) begin
        if (bg_valid_q && (bg_op_q != OP_SCATTER)) begin
            for (int unsigned b = 0; b < BEATS; b++) begin
                if (bg_oh_q[b]) begin
                    for (int unsigned l = 0; l < BEAT_LANES; l++) begin
                        if (bg_op_q == OP_LINE_READ) begin
                            out_data_q[(b*BEAT_LANES + l)*WORD_W +: WORD_W] <=
                                line_src[(b*BEAT_LANES + l)*WORD_W +: WORD_W];
                        end else begin
                            out_data_q[(b*BEAT_LANES + l)*WORD_W +: WORD_W] <=
                                gath_ext[l];
                        end
                    end
                end
            end
        end
    end

    // no-reset: the result metadata is read only when out_valid_q (reset) is
    // set.
    always_ff @(posedge clk) begin
        if (final_beat) begin
            out_op_q   <= bg_op_q;
            out_mask_q <= mask_q;
            out_tag_q  <= tag_q;
        end
    end

endmodule
