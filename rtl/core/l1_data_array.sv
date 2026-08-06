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
//                              waiting lanes are extracted from that same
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
// PORT SERIALIZATION — HOW THE TWO ARRAY PORTS SHARE A CYCLE
//
// `prim_ram_sdp_be`'s MIXED-PORT read-during-write is DONT_CARE: a read
// accepted on the same edge as a write TO THE SAME ROW returns an UNDEFINED
// line. A read and a write to DIFFERENT rows are unconditionally defined — the
// wrapper's two ports are independent — and this unit spends that fact rather
// than forbidding the coincidence outright: the grant rule refuses exactly the
// cases that are undefined or misordered, so a load behind a store to another
// line keeps the full port cadence. Three facts compose into the guarantee:
//
//   1. THE ARRAY IS READ ONLY ON A GRANT CYCLE. `rd_en` is `grant` AND'd with
//      "this command reads" (GATHER, LINE_READ). The line lands on the array's
//      output register TWO cycles later, in time for fabric beat 0, and the
//      wrapper's documented hold (`rd_en` low updates nothing) keeps it stable
//      for the whole beat run. No beat ever re-reads, and one command port
//      cannot present two commands, so at most one read is accepted per cycle.
//   2. THE ARRAY IS WRITTEN ON A GRANT CYCLE (a FILL's whole-line install, full
//      byte enables, straight off the command register) OR ON A SCATTER'S
//      FABRIC BEAT CYCLES (the composed partial line). Nothing else writes.
//   3. THE GRANT RULE REFUSES THE UNDEFINED AND THE MISORDERED. A scatter has
//      WRITES OUTSTANDING from its grant until its final fabric beat — it sits
//      in the select stage, then the fabric stage, and every fabric beat is one
//      array write. While any scatter is in that state, `cmd_stall` is asserted
//      — beyond the ordinary busy condition — for
//        - any FILL, whose install needs the one write port a beat write may
//          already own that cycle, and which must in any case land after the
//          store it follows; and
//        - a GATHER or LINE_READ whose `cmd_row_q` EQUALS the scatter's row.
//      A different-row reader is granted, and a SCATTER is never refused by
//      this term (its first beat write lands the cycle AFTER the retiring
//      store's last — under a store stream the write port carries one write
//      every cycle, and no cycle ever carries two).
//
// Two guarantees fall out of 1-3. (a) NO UNDEFINED READ: the only cycle that
// can enable both ports is a reader granted during a scatter's tail writes,
// and the rule makes its row differ from the scatter's — the sole row any
// in-flight write targets. (b) WRITE-BEFORE-READ ORDER (§5.4): a read accepted
// at edge C sees every write accepted at a STRICTLY EARLIER edge (the
// wrapper's contract — a same-edge collision is the DONT_CARE corner the rule
// refuses), and the rule holds
// a same-row reader until the whole in-flight store has been accepted, so a
// gather issued behind a store to the same line sees all of it. A fill's
// install is one write at its own grant, strictly before any later grant's
// read, so read-after-fill needs no extra term.
//
// WHAT THE RULE COSTS: a same-row reader — which is exactly the §5.3.2
// write-through staging LINE_READ of the line just composed — or a FILL behind
// a store is granted TWO cycles after the port's ordinary regrant point. Every
// other handoff (store -> store, store -> different-row reader, and anything at
// all with no store in flight) keeps the full one-operation-per-BEATS cadence.
// The comparator this buys is one ROW_W equality per pipeline stage in the
// `cmd_stall` cone; the alternative — refusing every non-store behind a store,
// as a strict rd_en/wr_en exclusion would — costs the same two cycles on EVERY
// load that follows a store, which is the common case in real code.
//
// ---------------------------------------------------------------------
// THE FIXED BEAT SEQUENCER AND ITS THREE PIPELINE STAGES
//
// BEATS = LANES / BEAT_LANES. A granted operation occupies the port for exactly
// BEATS beats REGARDLESS OF LANE POPULATION — a one-lane secondary drain costs
// what a 32-lane extraction costs. There is no early exit and no
// population-dependent control. Beat g serves the LANE SLICE
// g*BEAT_LANES .. g*BEAT_LANES+BEAT_LANES-1, so the lane group a beat carries
// is hardwired, not selected.
//
// Writing G for the grant cycle, the pipeline is:
//
//   ARRAY READ  Cycle G. The read is issued on the grant cycle; the bank's
//               internal read register and the block's OUTPUT REGISTER are its
//               two stages, so the line stands on `rd_line_q` from cycle G+2
//               and holds until the next accepted read.
//   SELECT      Cycles G+1 .. G+BEATS. A BEATS:1 mux over the operand record
//               extracts one beat's lane group — BEAT_LANES offsets, active
//               bits and store words — and lands it in the narrow BEAT-GROUP
//               RANK together with the operation's controls. Its cone is
//               record flops -> one mux level -> rank flops, and nothing else.
//   FABRIC      Cycles G+2 .. G+BEATS+1. Beat g runs at cycle G+2+g. The
//               gather cone and the store compose launch from the BEAT-GROUP
//               RANK, so the select's fan-out (one beat index steering ~1,300
//               mux cells) is not in series with the word decode, the routing
//               and the byte shaping.
//
// THE SELECT STAGE RUNS EXACTLY ONE BEAT AHEAD OF THE FABRIC, and the array's
// two read stages are what pay for beat 0's select: the line is not on
// `rd_line_q` until G+2 in any case, so the mux gets that cycle for free and
// EVERY beat — beat 0 included — comes through it. There is no beat-0 special
// case and no path from the command wires into the rank.
//
// REGRANT ONE BEAT EARLY. The resource that paces the port is the SELECT stage,
// not the fabric: a command granted at cycle C begins selecting at C+1, so the
// earliest legal grant is the retiring operation's LAST SELECT CYCLE, which is
// its PENULTIMATE FABRIC BEAT, cycle G+BEATS. `cmd_stall` drops there and stays
// down (subject only to the write-turnaround rule above), so a stream of
// operations sustains ONE PER BEATS CYCLES with no bubble and the successor's
// array read overlaps the retiring operation's last two beats.
//
// WHAT THE EARLY REGRANT COSTS: PER-OPERATION STATE MUST RIDE THE PIPELINE. The
// new grant reloads the operand record at the edge into cycle G+BEATS+1 — one
// cycle BEFORE the retiring operation's final fabric beat. Anything the fabric
// stage still reads on that beat therefore cannot live in the record alone:
//
//   - THE OPERATION CONTROLS (op, size, signedness, the fill-source select),
//     THE WRITE ROW and THE RESULT METADATA (lane mask, tag) are copied from
//     the record into the BEAT-GROUP RANK on every select cycle, alongside the
//     lane group. The rank the fabric reads therefore always describes the
//     operation whose beat it is carrying — a scatter's last two beats write
//     ITS row, and the result rank publishes ITS mask and tag.
//   - A FILL'S EXTRACTION SOURCE — the whole installed line — is staged into
//     `fill_line_q` on the operation's FIRST select cycle and held for the run.
//     A fill cannot read its line back out of the array (the install and the
//     extraction are one operation, and the array cannot answer a read of the
//     row it is writing on the same edge), so this is the one wide structure
//     the early regrant forces into the fabric. It is loaded once per fill and
//     replaced only at the edge that ENDS the retiring operation's final beat
//     — an overlapping successor fill's first select cycle IS that final-beat
//     cycle, so the margin is the nonblocking edge, not a cycle of slack.
//   - THE ARRAY'S READ OUTPUT NEEDS NOTHING. The successor's read is accepted
//     at G+BEATS and appears at G+BEATS+2 — the first cycle the retiring
//     operation no longer needs `rd_line_q`. The block's own two-stage read
//     pipeline is exactly the depth the overlap wants, which is why there is
//     no line-holding register here.
//
// The operand record itself is read ONLY by the select stage and by the grant
// rule, both of which run combinationally before the edge that reloads it.
//
// TIMING RELATIVE TO THE SIM. `out_valid_q` is asserted BEATS + 2 cycles after
// the grant cycle, where the timing model's apply lands BEATS cycles after it.
// SUSTAINED THROUGHPUT MATCHES (one operation per BEATS cycles) except for the
// two-cycle store -> same-row-reader / store -> fill turnaround above, which
// the timing model does not have at all; LATENCY IS TWO CYCLES LONGER. Both
// divergences are registered rather than absorbed silently: one cycle is the
// select stage (the command carries a full line, 32 lane words and 32 byte
// offsets, and routing all three into a 32:1 select fabric in the producer's
// own cycle would put the producer's address path and this fabric in one
// period), and one is the banks' output register, which keeps the gather cone's
// launch inside the M10K instead of paying a flow-through read's Tco and its
// block->fabric clock skew. Separately, the STORE PATH AS A WHOLE costs more
// port grants than the sim charges: the sim queues the write-through at the
// scatter's own final beat, while here the composed line lives in the array and
// its write-through staging is a second grant (LINE_READ) — an open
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
//     the lane mask, the row, the tag and the operation controls — latched once
//     at grant. The payload port is overloaded by design: per-lane store words
//     for a SCATTER, the whole line for a FILL. Both are 1,024 bits and both
//     are sliced by the same SELECT stage, so the overload costs one 1,024-bit
//     register instead of two.
//   - THE SELECT STAGE and THE BEAT-GROUP RANK: one mux and one narrow register
//     serve every operation, and the operation controls, row and result
//     metadata travel in the rank alongside the lane group they describe.
//   - THE SEQUENCER: the select stage's valid bit and beat one-hot, the fabric
//     stage's valid bit and beat one-hot (a straight one-cycle delay of the
//     select stage's), and `cmd_stall`.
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
//     per-lane byte rotate and size/sign extend. `fill_line_q` is its second
//     source (see the pipeline section) and is charged here: a fill extracts
//     from the payload it is installing, never from the array.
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

    // Result out (REGISTERED forward). Valid for one cycle, BEATS + 2 cycles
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
    // granted this cycle. It is a function of `cmd_op_q` and `cmd_row_q` (the
    // write-turnaround term refuses only fills and same-row readers, so a
    // scatter or a different-row reader may be granted on a cycle another
    // command would be refused) — the controller must not derive `cmd_op_q` or
    // `cmd_row_q` combinationally from `cmd_stall`, which would loop.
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
    // Two stage valids and two travelling beat one-hots. The SELECT stage's
    // pair is the master — it is what the grant rule paces — and the FABRIC
    // stage's pair is a straight one-cycle delay of it, so a beat's state
    // rides with the lane group it describes rather than being re-derived from
    // a counter. The select one-hot is a register rather than a decode of the
    // fabric's so its ~1,300-cell mux fan-out launches from a flop the fitter
    // can place and replicate independently of the fabric-side enables.
    logic [BEATS-1:0] sel_oh_q;
    logic             sel_valid_q;
    logic             sel_last;
    logic [BEATS-1:0] bg_oh_q;
    logic             bg_valid_q;
    logic             bg_last;
    logic             grant;

    // Write-turnaround terms (see PORT SERIALIZATION). A scatter has writes
    // outstanding from its grant until its final fabric beat, which spans both
    // stages: the select stage carries it before its first beat write, the
    // fabric stage during them. Each stage compares against the row IT holds,
    // because at the regrant overlap the two stages carry different operations.
    logic sel_store_pending;
    logic bg_store_pending;
    logic cmd_is_fill;
    logic cmd_reads;
    logic cmd_port_conflict;

    assign sel_last  = sel_oh_q[BEATS-1];
    assign bg_last   = bg_oh_q[BEATS-1];

    // The port is blocking unless the select stage is idle or running its LAST
    // select cycle — the retiring operation's penultimate fabric beat, where a
    // grant overlaps with no bubble. The one exception is the write turnaround.
    assign cmd_stall = (sel_valid_q && !sel_last) || cmd_port_conflict;
    assign grant     = cmd_valid_q && !cmd_stall;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sel_valid_q <= 1'b0;
            bg_valid_q  <= 1'b0;
        end else begin
            sel_valid_q <= grant || (sel_valid_q && !sel_last);
            bg_valid_q  <= sel_valid_q;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            sel_oh_q <= '0;
            bg_oh_q  <= '0;
        end else begin
            bg_oh_q <= sel_oh_q;
            if (grant) begin
                sel_oh_q <= BEAT0_OH;
            end else if (sel_valid_q) begin
                sel_oh_q <= sel_oh_q << 1;
            end
        end
    end

    // ---- operand record ----------------------------------------------------
    // Loaded once at grant; read by the SELECT stage and by the grant rule,
    // both of which run before the edge that reloads it on an overlapping
    // regrant. Nothing in the FABRIC stage reads it — see the header's
    // early-regrant section.
    logic [LANES*OFF_W-1:0]  off_q;
    logic [LANES*WORD_W-1:0] payload_q;
    logic [LANES-1:0]        mask_q;
    logic [ROW_W-1:0]        row_q;
    logic [TAG_W-1:0]        tag_q;
    logic [1:0]              op_q;
    logic [1:0]              size_q;
    logic                    sgn_q;

    // no-reset: the operand record is read only while sel_valid_q (reset) is
    // set, and is loaded in full at every grant.
    always_ff @(posedge clk) begin
        if (grant) begin
            off_q     <= cmd_off_q;
            payload_q <= cmd_payload_q;
            mask_q    <= cmd_mask_q;
            row_q     <= cmd_row_q;
            tag_q     <= cmd_tag_q;
            op_q      <= cmd_op_q;
            size_q    <= cmd_size_q;
            sgn_q     <= cmd_signed_q;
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
    // The live slice's offsets, active bits and store words, plus everything
    // else the FABRIC stage needs about the operation: the controls that steer
    // the two directions, the row a scatter's beat writes, and the metadata the
    // result rank publishes. All of it is copied from the record on every
    // select cycle, which is what keeps the retiring operation's final beat
    // correct across an overlapping regrant.
    logic [GRP_OFF_W-1:0]  bg_off_q;
    logic [BEAT_LANES-1:0] bg_act_q;
    logic [GRP_DATA_W-1:0] bg_data_q;
    logic [1:0]            bg_op_q;
    logic                  bg_fill_q;
    logic [1:0]            bg_size_q;
    logic                  bg_sgn_q;
    logic [ROW_W-1:0]      bg_row_q;
    logic [LANES-1:0]      bg_mask_q;
    logic [TAG_W-1:0]      bg_tag_q;

    // no-reset: the rank is read only while bg_valid_q (reset) is set.
    // bg_fill_q is the line-source select, given its own flop so its 1,024-cell
    // fan-out launches from a register the fitter can replicate rather than
    // from a decode of bg_op_q.
    always_ff @(posedge clk) begin
        if (sel_valid_q) begin
            bg_off_q  <= sel_off;
            bg_act_q  <= sel_act;
            bg_data_q <= sel_data;
            bg_op_q   <= op_q;
            bg_fill_q <= (op_q == OP_FILL);
            bg_size_q <= size_q;
            bg_sgn_q  <= sgn_q;
            bg_row_q  <= row_q;
            bg_mask_q <= mask_q;
            bg_tag_q  <= tag_q;
        end
    end

    // ---- the array and its two line sources --------------------------------
    // A GATHER or LINE_READ reads the array on its grant cycle; the banks'
    // output register presents the line two cycles later, in time for fabric
    // beat 0, and the wrapper's hold semantics keep `rd_line_q` stable for the
    // whole beat run. A FILL extracts from the payload it is installing
    // instead: the install and the extraction are one operation, and the array
    // cannot answer a read of the row it is writing on the same edge. That
    // payload is staged into `fill_line_q` one cycle behind the record so it
    // survives an overlapping regrant (see the header).
    logic                  rd_en;
    logic                  wr_en;
    logic [ROW_W-1:0]      wr_row;
    logic [LINE_BITS-1:0]  wr_data;
    logic [LINE_BYTES-1:0] wr_be;
    logic [LINE_BITS-1:0]  rd_line_q;
    logic [LINE_BITS-1:0]  fill_line_q;
    logic [LINE_BITS-1:0]  line_src;
    logic                  fill_install;
    logic                  fill_stage;

    assign rd_en = grant && ((cmd_op_q == OP_GATHER) || (cmd_op_q == OP_LINE_READ));
    assign fill_install = grant && (cmd_op_q == OP_FILL);
    assign fill_stage = sel_valid_q && sel_oh_q[0] && (op_q == OP_FILL);
    assign line_src = bg_fill_q ? fill_line_q : rd_line_q;

    // no-reset: fill_line_q is read only while bg_valid_q (reset) is set, and
    // only for an operation whose own first select cycle loaded it.
    always_ff @(posedge clk) begin
        if (fill_stage) begin
            fill_line_q <= payload_q;
        end
    end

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

    // ---- the grant rule's write-turnaround terms ---------------------------
    // A scatter's writes are outstanding from its grant (it is then in the
    // select stage) through its final fabric beat. Both stages are tested
    // because at the regrant overlap they carry different operations.
    assign sel_store_pending = sel_valid_q && (op_q    == OP_SCATTER);
    assign bg_store_pending  = bg_valid_q  && (bg_op_q == OP_SCATTER);
    assign cmd_is_fill       = (cmd_op_q == OP_FILL);
    assign cmd_reads         = (cmd_op_q == OP_GATHER) || (cmd_op_q == OP_LINE_READ);

    assign cmd_port_conflict =
        (sel_store_pending && (cmd_is_fill || (cmd_reads && (cmd_row_q == row_q))))
     || (bg_store_pending  && (cmd_is_fill || (cmd_reads && (cmd_row_q == bg_row_q))));

    // ---- shared word decode ------------------------------------------------
    // One 5-to-32 one-hot per beat lane, consumed as the gather's AND-OR select
    // and as the store compose's per-word hit term.
    logic [LINE_WORDS-1:0] word_oh [BEAT_LANES];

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

        assign word_oh[gl] = {{(LINE_WORDS-1){1'b0}}, 1'b1}
                                 << g_off[gl][OFF_W-1:BSEL_W];

        // GATHER cone: a one-hot AND-OR over the whole line source, sharing the
        // decode above with the store compose.
        always_comb begin
            gath_word[gl] = '0;
            for (int unsigned w = 0; w < LINE_WORDS; w++) begin
                gath_word[gl] = gath_word[gl]
                    | ({WORD_W{word_oh[gl][w]}} & line_src[w*WORD_W +: WORD_W]);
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
                    if (bg_act_q[l] && word_oh[l][w] && sc_be[l][by]) begin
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
    // register with every byte enabled, and a store's per-beat compose, whose
    // row comes from the rank so the retiring store's last beats write ITS row
    // and not an overlapping successor's.
    always_comb begin
        wr_en   = 1'b0;
        wr_row  = bg_row_q;
        wr_data = beat_data;
        wr_be   = beat_be;
        if (fill_install) begin
            wr_en   = 1'b1;
            wr_row  = cmd_row_q;
            wr_data = cmd_payload_q;
            wr_be   = BE_ALL;
        end else if (bg_store_pending) begin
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
    // pulse, so slots become visible atomically (§5.2.1) — and a successor
    // granted at the regrant point does not write its own beat 0 into the rank
    // until the edge that ENDS the pulse.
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
    // set. It comes from the RANK, not the record: the record already carries
    // an overlapping successor by the final beat.
    always_ff @(posedge clk) begin
        if (final_beat) begin
            out_op_q   <= bg_op_q;
            out_mask_q <= bg_mask_q;
            out_tag_q  <= bg_tag_q;
        end
    end

endmodule
