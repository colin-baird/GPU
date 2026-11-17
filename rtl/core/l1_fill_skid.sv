// l1_fill_skid: the L1 data cache's in-order fill-beat queue between the transport's
// fill-beat presentation and the data array's install port; a fetched line rests here as
// beats in block RAM (`fifo_ram`), never as a full-width register.
//
// Spec: §5.3.1 *Load miss fill path*, §5.3.4 (read ids and ranges), §5.6.1 (beat order).
// Sim mirror: none; the timing model is data-free (§5.4) and delivers a fill as one event.
//
// Ports:
//   fill_beat_*_q  REGISTERED in from `lsu_mem_if`, guaranteed-accept; no backward wire,
//                  because `readdatavalid` cannot be backpressured (§5.6.1).
//   head_*_q       REGISTERED out, show-ahead (`fifo_ram`'s contract): `head_idx_q` is the
//                  MSHR index, `head_beat_q` the beat's position in its line.
//   head_pop       COMBINATIONAL in from the data array's install run (`fill_beat_taken`).
//
// Parameters: NUM_MSHRS and LINE_BEATS powers of two, LINE_BEATS >= 2, MEM_ID_W > IDX_W,
// DEPTH >= 4; each is an elaboration guard below.
//
// Input contracts (unchecked here; the producer owns them):
//   - At most one beat per cycle; one read's beats arrive in ascending index order under one
//     id (§5.6.1).
//   - `head_pop` only while `head_valid_q`.
//   - Every input is a flop output and is low during reset.
//
// Invariants:
//   1. Only ids in [0, NUM_MSHRS) are enqueued; higher ids name copy-engine line buffers
//      (§5.3.4) and pass by. `l1_mshr`'s receipt screen uses the same range convention.
//   2. The queue never overflows: an MSHR is released one cycle after its drain grant, which
//      follows the install that popped its beats, so at most NUM_MSHRS lines are un-popped
//      and DEPTH = NUM_MSHRS * LINE_BEATS suffices. `full_q` is unread; unchecked.
//   3. Head-of-line blocking cannot deadlock: a head deferred by a pinned set (§5.3.3) waits
//      on a chain whose drains need only the array command port and the tag array, neither
//      of which the parked fill holds.
//   4. A pop at T presents the next entry at T+1 when two or more are queued, so an install
//      pops one beat per cycle across its write run.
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

    // Fill beat in (REGISTERED, guaranteed-accept); ids outside [0, NUM_MSHRS) are ignored.
    input  logic                          fill_beat_valid_q,
    input  logic [MEM_ID_W-1:0]           fill_beat_id_q,
    input  logic [$clog2(LINE_BEATS)-1:0] fill_beat_idx_q,
    input  logic [DATA_W-1:0]             fill_beat_data_q,

    // Head out (REGISTERED, show-ahead). `head_beat_q` is what the controller reads to find
    // a line's first beat; the array derives its write quarter from its own sequencer.
    output logic                          head_valid_q,
    output logic [$clog2(NUM_MSHRS)-1:0]  head_idx_q,
    output logic [$clog2(LINE_BEATS)-1:0] head_beat_q,
    output logic [DATA_W-1:0]             head_data_q,

    // Pop in (COMBINATIONAL backward from the data array's install run).
    input  logic                          head_pop
);

    localparam int unsigned IDX_W  = $clog2(NUM_MSHRS);
    localparam int unsigned BEAT_W = $clog2(LINE_BEATS);
    localparam int unsigned REC_W  = DATA_W + BEAT_W + IDX_W;
    localparam int unsigned DEPTH  = NUM_MSHRS * LINE_BEATS;
    localparam int unsigned CNT_W  = $clog2(DEPTH + 1);

    // Elaboration guards (house static-assert idiom: a violation instantiates a missing module).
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

    // ---- range screen (§5.3.4) ---------------------------------------------
    // Must agree with `l1_mshr`'s receipt screen on the same wires. Because only L1 ids are
    // queued, the record carries an IDX_W-bit index rather than the MEM_ID_W-bit id.
    logic             beat_mine;
    logic [IDX_W-1:0] beat_idx;

    assign beat_mine = fill_beat_valid_q
                       && (fill_beat_id_q[MEM_ID_W-1:IDX_W] == '0);
    assign beat_idx  = fill_beat_id_q[IDX_W-1:0];

    // ---- queue ------------------------------------------------------------
    // Record {data, beat, MSHR index}, DEPTH x REC_W bits: large enough for block RAM
    // (`fifo_ram`) rather than flops.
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

    // ---- unread occupancy outputs --------------------------------------------
    // Sunk for lint; the queue cannot fill (header invariant 2).
    logic unused_occupancy_sink;
    assign unused_occupancy_sink = full_q && (|size_q) && (|pushes_q);

endmodule
