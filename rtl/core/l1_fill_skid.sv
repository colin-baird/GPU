// l1_fill_skid — the L1 data cache's FILL STAGING SKID (spec §5.3.1 *Load miss
// fill path*, §5.3.4): the in-order beat queue between the external-memory
// transport's fill-beat presentation and the data array's install port. It is
// the only place a fetched line rests between the Avalon pins and the banks,
// and it holds that line as BEATS, in block RAM, never as a 1,024-bit register.
//
// It answers exactly one question — "which fill beat installs next?" — and owns
// exactly one piece of state, the queue. It knows nothing about tags, sets,
// pins or chains; the id it carries is opaque to it beyond the range screen.
//
// NO SIM COUNTERPART. The timing model is data-free (§5.4) and its fill
// delivery is one event, so nothing in it mirrors this queue; the L2/L3
// reference for the unit is its own contract below, in the `rtl/common/`
// posture rather than the timing-model-stage one.
//
// ---------------------------------------------------------------------
// WHY THE BEATS PARK HERE RATHER THAN IN THE MSHR FILE
//
// `readdatavalid` cannot be backpressured (§5.6.1), and the data array's
// command port is busy with whatever it was already granted. Something must
// absorb the beats in between, and the choice is where and in what shape:
//
//   - PER-MSHR WHOLE-LINE REGISTERS cost `NUM_MSHRS` x LINE_BITS flops (4,096
//     at the shipped shape) and force the line to exist at full width, which
//     is the shape this datapath exists not to build.
//   - THIS QUEUE costs `NUM_MSHRS * LINE_BEATS` x (DATA_W + a few tag bits) of
//     block RAM through `fifo_ram` + `prim_ram_sdp`, and the line never exists
//     at full width anywhere: it arrives a quarter at a time and is written to
//     the array a quarter at a time.
//
// DEPTH IS THE STRUCTURAL CEILING, NOT A SIZING GUESS. Only `NUM_MSHRS` L1 read
// ids exist (§5.3.4 — an id IS an MSHR index, unique while outstanding), each
// read returns exactly `LINE_BEATS` beats, and an entry cannot be reallocated
// until it is released, which happens one cycle after its DRAIN'S GRANT —
// strictly after the install that popped its beats, since a line's drain
// cannot even be requested until its install has completed. At most `NUM_MSHRS` lines are
// therefore un-popped at once and `DEPTH = NUM_MSHRS * LINE_BEATS` can never be
// exceeded. `full_q` is consequently unreachable and unread, in the `fifo_ram`
// legality tradition: a queue that silently drops a fill is a queue whose bugs
// surface a hundred cycles away from their cause.
//
// ---------------------------------------------------------------------
// IN-ORDER, WITH HEAD-OF-LINE BLOCKING ACCEPTED
//
// The queue is FIFO and the array installs from the head, so a fill whose
// target set is pinned (§5.3.3's deferral) parks at the head while later fills
// queue behind it. That is a deliberate acceptance, and it is deadlock-free:
// the pin that defers the head clears when the chain it belongs to has drained,
// and neither that chain's drains nor its primary's install need anything from
// the beats stuck behind the head — they need the array's command port and the
// tag array, both of which the parked fill is not holding. The queue delays
// installs; it cannot wedge them.
//
// ---------------------------------------------------------------------
// THE RECORD, AND WHY THE ID SHRINKS
//
// One entry is {MSHR index, beat index, beat data}. The ID SCREEN IS HERE: ids
// outside [0, `NUM_MSHRS`) name copy-engine line buffers (§5.3.4) and are not
// this queue's, so they pass by untouched — which is also what lets the record
// carry an `IDX_W`-bit index rather than the transport's full `MEM_ID_W` id,
// and what makes the depth argument above a closed one. `NUM_MSHRS` is a power
// of two (guarded), so the screen is a zero-compare on the bits above the
// index.
//
// The BEAT INDEX travels with the data even though the array derives the write
// quarter from its own beat sequencer: it is what the controller reads to know
// the head is a line's first beat, and it is the field an in-order check keys
// on (the smoke TB asserts it today; the SVA form is owed at settle).
//
// ---------------------------------------------------------------------
// CHANNEL CONTRACTS (timing_discipline.md classification in the port list)
//
//   - fill_beat_*_q: REGISTERED forward from the transport, GUARANTEED-ACCEPT.
//     No backward wire exists and none can: the port cannot be stalled.
//   - head_*_q: REGISTERED forward, show-ahead (`fifo_ram`'s contract). The
//     consumer reads the head the way it reads any registered port.
//   - head_pop: COMBINATIONAL backward (producer = the consumer that owns the
//     head, consumer = this unit). ILLEGAL while `!head_valid_q`.
//
// A pop at cycle T presents the next entry at T+1 whenever the queue held two
// or more entries (`fifo_ram`'s pop-to-next-head promise), which is what lets
// the array pop one beat per cycle across an install's whole write run.
//
// INPUT CONTRACTS (unguarded — the producer owns them)
//   - `fill_beat_*_q` presents at most one beat per cycle, and the beats of one
//     read arrive in ascending index order under one id (§5.6.1).
//   - `head_pop` while `!head_valid_q` is ILLEGAL.
//   - Every input group is a flop output and is low during reset.
module l1_fill_skid #(
    // MSHR entries = the L1's read ids (§5.3.4). Must be a power of two.
    parameter int unsigned NUM_MSHRS  = lsu_pkg::NUM_MSHRS,
    // Transport read-id width; this unit owns [0, NUM_MSHRS).
    parameter int unsigned MEM_ID_W   = lsu_pkg::MEM_ID_W,
    // Beats per line (§5.6.1). Power of two, at least two.
    parameter int unsigned LINE_BEATS = lsu_pkg::LINE_BEATS,
    // Beat width — one quarter line at the shipped geometry.
    parameter int unsigned DATA_W     = lsu_pkg::AVL_DATA_W
) (
    input  logic                          clk,
    input  logic                          rst_n,

    // Fill beat in (REGISTERED forward from `lsu_mem_if`, guaranteed-accept).
    // A beat whose id is outside this unit's range is ignored.
    input  logic                          fill_beat_valid_q,
    input  logic [MEM_ID_W-1:0]           fill_beat_id_q,
    input  logic [$clog2(LINE_BEATS)-1:0] fill_beat_idx_q,
    input  logic [DATA_W-1:0]             fill_beat_data_q,

    // Head out (REGISTERED forward, show-ahead). `head_idx_q` is the MSHR
    // index the beat belongs to, `head_beat_q` its position in that line.
    output logic                          head_valid_q,
    output logic [$clog2(NUM_MSHRS)-1:0]  head_idx_q,
    output logic [$clog2(LINE_BEATS)-1:0] head_beat_q,
    output logic [DATA_W-1:0]             head_data_q,

    // Backward control in (COMBINATIONAL: producer = the head's consumer —
    // the data array's install run — consumer = this unit). Illegal while
    // `!head_valid_q`.
    input  logic                          head_pop
);

    localparam int unsigned IDX_W  = $clog2(NUM_MSHRS);
    localparam int unsigned BEAT_W = $clog2(LINE_BEATS);
    localparam int unsigned REC_W  = DATA_W + BEAT_W + IDX_W;
    localparam int unsigned DEPTH  = NUM_MSHRS * LINE_BEATS;
    localparam int unsigned CNT_W  = $clog2(DEPTH + 1);

    // Elaboration guards, in the house static-assert idiom (an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME and costs nothing when it holds).
    localparam int BAD_MSHR_COUNT = ((1 << IDX_W) != NUM_MSHRS) ? 1 : 0;
    localparam int BAD_LINE_BEATS = (((1 << BEAT_W) != LINE_BEATS)
                                     || (LINE_BEATS < 2)) ? 1 : 0;
    localparam int BAD_ID_WIDTH   = (MEM_ID_W < IDX_W + 1) ? 1 : 0;
    localparam int BAD_DEPTH      = (DEPTH < 4) ? 1 : 0;
    generate
    if (BAD_MSHR_COUNT != 0) begin : g_mshr_count_guard
        l1_fill_skid_mshr_count_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_LINE_BEATS != 0) begin : g_line_beats_guard
        l1_fill_skid_line_beats_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_ID_WIDTH != 0) begin : g_id_width_guard
        l1_fill_skid_transport_id_must_be_wider_than_the_mshr_index u_static_assert ();
    end
    if (BAD_DEPTH != 0) begin : g_depth_guard
        l1_fill_skid_depth_must_be_at_least_the_fifo_output_path u_static_assert ();
    end
    endgenerate

    // ---- the range screen (§5.3.4) -----------------------------------------
    // `l1_mshr` computes this same zero-compare off the same wires for its
    // receipt tracking; the two copies must agree on the range convention
    // ([0, NUM_MSHRS) = L1, above = copy engine), and each header names the
    // other.
    logic             beat_mine;
    logic [IDX_W-1:0] beat_idx;

    assign beat_mine = fill_beat_valid_q
                       && (fill_beat_id_q[MEM_ID_W-1:IDX_W] == '0);
    assign beat_idx  = fill_beat_id_q[IDX_W-1:0];

    // ---- the queue ----------------------------------------------------------
    // `fifo_ram` rather than `fifo_reg`: DEPTH x REC_W is 4,160 bits, which in
    // flops would hand back exactly what deleting the per-MSHR line registers
    // won (rtl/common/'s pick rule — flop the small ones, block-RAM the ones
    // that warrant it). The storage is `prim_ram_sdp` inside that FIFO, which
    // is the only legal place for it (contract rule 2).
    logic [REC_W-1:0] head_rec_q;
    logic             full_q;
    logic [CNT_W-1:0] size_q;
    logic [CNT_W:0]   pushes_q;

    fifo_ram #(
        .WIDTH (REC_W),
        .DEPTH (DEPTH)
    ) u_beats (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (beat_mine),
        .push_data    ({fill_beat_data_q, fill_beat_idx_q, beat_idx}),
        .head_valid_q (head_valid_q),
        .head_data_q  (head_rec_q),
        .full_q       (full_q),
        .size_q       (size_q),
        .pushes_q     (pushes_q),
        .pop          (head_pop),
        .stall        (1'b0)
    );

    assign head_idx_q  = head_rec_q[0 +: IDX_W];
    assign head_beat_q = head_rec_q[IDX_W +: BEAT_W];
    assign head_data_q = head_rec_q[IDX_W + BEAT_W +: DATA_W];

    // ---- occupancy outputs this unit does not read --------------------------
    // The depth is the structural ceiling (see the header), so the queue can
    // never be full and nothing here steers anything. They are sunk rather
    // than left dangling so the lint gate keeps its teeth everywhere else —
    // the `lsu_mem_if` / `mem_bus_wrapper` idiom.
    logic unused_occupancy_sink;
    assign unused_occupancy_sink = full_q && (|size_q) && (|pushes_q);

endmodule
