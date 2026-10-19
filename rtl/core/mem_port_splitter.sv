// mem_port_splitter — the per-SM 1:C external-memory port splitter that sits
// at `soc_top`'s port seam (spec §6.8's multi-channel port widening, §5.6.1's
// Avalon attach on both faces). It routes WHOLE BURSTS by address across C
// downstream channel planes and restores per-SM read-issue order on the way
// back, so that everything above this seam keeps seeing exactly the
// single-port §5.6.1 contract it was written against.
//
// SIM COUNTERPART: `MemPortSplitter` (sim/src/timing/mem_port_splitter.cpp),
// the multi-SM timing model's mirror of this seam — line-level commands,
// one-beat-per-cycle presentation: the +1 command rank, the +2 response
// (beat FIFO head plus presentation register), the ticket-ordered presenter
// and the admission-counted posted-write bound. No L2 capture or L3 lockstep is
// built against it: this module's unit reference is the documented contract
// below, exercised by a TB's Avalon slave models — the same posture as an
// `rtl/prim/` wrapper's artifact-4 semantics.
//
// ---------------------------------------------------------------------
// WHY THIS MODULE EXISTS AT ALL
//
// `lsu_mem_if` recovers a fill's identity from an in-order pending queue and
// `mem_bus_wrapper` attributes returning beats by counting them against that
// queue's head — neither carries a response tag. Widening one SM onto several
// memory channels makes returns arrive out of issue order, which those two
// units would silently mis-attribute into the wrong cache line: the tree's
// highest-severity bug class. The splitter exists precisely so they never see
// an out-of-order return, and is the reason neither unit is modified.
//
// ---------------------------------------------------------------------
// THE FOUR INVARIANTS
//
//   I1 — ISSUE-ORDER PRESENTATION (the load-bearing one). Read-return beats
//        are presented upstream in exact read-issue order, in ascending beat
//        index, at most one beat per cycle, exactly LINE_BEATS beats per read.
//        The ticket FIFO is the issue-order record and the presenter is the
//        only thing that ever drives the upstream response face.
//   I2 — SAME-LINE TRAFFIC SHARES A CHANNEL, IN ORDER. The line→channel map
//        is a pure address bit-field at a granularity no smaller than a line
//        (elaboration-guarded below), so a burst can never straddle; and the
//        per-channel command sequence is a subsequence of upstream arrival
//        order, because the only staging in front of a channel is the
//        strictly-ordered input skid and that channel's own 1-deep skid,
//        each of which loads and unloads in order. §5.4's store→load
//        guarantee therefore carries per channel exactly as it did per port.
//   I3 — CROSS-CHANNEL REORDERING TOUCHES ONLY DIFFERENT-LINE TRAFFIC, whose
//        mutual order §5.4 does not promise. Same legality argument the
//        transport's read-ordering screen already uses.
//   I4 — THE DRAIN SEES THE SPLITTER. This module holds in-flight state
//        `sm_top` cannot observe, so its `idle` output folds into the per-SM
//        drain predicates at the `soc_top` seam (§6.5's DONE and §4.9.1's
//        grid-barrier drain). `idle` plus the write-completion counter is what
//        makes "every store of the epoch is in external memory" true across
//        channels.
//
// ---------------------------------------------------------------------
// STRUCTURE
//
//   up_* (slave) ──> [input skid] ──decode/admit──> [skid]────> ch_*[0]
//        ▲    (registered stop)                     [skid]────> ch_*[1]
//        │                                            ...          │
//        │            ┌── ticket FIFO ──┐                          │
//   presenter <───────┤  beat FIFO[c]   │<─────────────────────────┘
//                     └─────────────────┘        ch_readdatavalid/readdata
//
// REQUEST PATH. The upstream face is already serialized (`mem_bus_wrapper`
// runs one command engine: a read is one command cycle, a write is a
// LINE_BEATS-beat burst), so the request side is an admission decision — an
// address decode plus room in the target channel's 1-deep skid — in front of
// one skid per channel. The channel skid is what decouples a
// `waitrequest`-ing channel from a request bound elsewhere — cross-channel
// overlap is the whole point of widening.
//
// THE UPSTREAM STOP IS REGISTERED BACKWARD, WITH A ONE-ENTRY INPUT SKID (the
// spec §4.7 form of a backward edge whose combinational cone would not
// route: the admission cone reaches through a channel's `waitrequest` —
// on the deployment target, the bridge's posted-write address compare — and
// this module's upstream master is the link's far-end presentation register,
// whose 332-bit enables must not hang off it). `up_waitrequest` is a flop:
// exactly "the input skid holds a beat". The contract at the face:
//
//   - A BEAT PRESENTED WHILE `up_waitrequest` IS LOW IS ALWAYS ACCEPTED THAT
//     CYCLE (Avalon: the master samples `waitrequest` on the cycle it
//     presents). It is either admitted straight into its channel's skid or,
//     if the admission rule refused it, parked in the input skid — and
//     `up_waitrequest` rises for the next cycle.
//   - THE BEAT AT HAND is the input-skid entry while one is held, else the
//     live face. The admission rule (room in the target channel's skid, the
//     write-admission gate) is evaluated on the beat at hand, and the order is
//     strict: a parked beat is admitted before any live beat, and a live beat
//     presented while the stop is high is held by the master, not taken. At
//     most one beat is admitted per cycle.
//   - THE STOP FALLS the cycle after the parked beat is admitted, and the
//     beat the master has been holding is accepted on that cycle.
//
// LATENCY. On the unstalled path nothing is added: a live beat admitted at
// cycle T is on its channel's face at T+1, exactly as a beat that never met
// the input skid. Backward, a refusal is OBSERVED ONE CYCLE LATE — the master
// sees the stop on the cycle after the refused beat, against the beat it
// presents next — and the input skid is what absorbs the beat taken during
// that lag. Once the refusal clears, the throughput is one beat per cycle
// again from the cycle the stop falls. A write burst's beats therefore stay
// consecutive with bubbles between them legal, and the beat parked in the
// input skid is simply the next beat of the same burst, one cycle behind
// the master's view of it.
//
// EVERYTHING ELSE IS EVALUATED AT ADMISSION, NOT AT THE FACE. The write-burst
// position `up_beat_q` advances when a write beat is admitted into a channel
// skid, so the beat at hand — parked or live — always stands at position
// `up_beat_q`; the write-admission gate tests that position on the beat at
// hand; the ticket FIFO is pushed when a read is admitted, which is arrival
// order because admission order is strict; and the posted-write counter
// counts admissions.
//
// RESPONSE PATH — THE REORDER CORE. Per-channel returns are themselves in
// order (the local slave contract; on AXI3 a single ARID per port), so no
// random-access reorder buffer exists. Three pieces:
//
//   1. TICKET FIFO — depth TICKET_DEPTH, entry = channel index, pushed when
//      a read is ADMITTED into its channel's skid. Admission order is the
//      face's arrival order (the input skid is strictly ordered ahead of the
//      live face), so that push order IS the issue order, and the splitter
//      never sees or needs a read id.
//   2. PER-CHANNEL BEAT FIFOs — AVL_DATA_W wide, RESP_FIFO_LINES × LINE_BEATS
//      deep. Beats land in arrival order, which per channel is issue order
//      restricted to that channel, so FIFO position alone attributes a beat to
//      its read: the presenter takes LINE_BEATS beats per ticket and needs no
//      per-channel beat counter of its own.
//   3. PRESENTER — reads the ticket head and drains that channel's FIFO at one
//      beat per cycle through a single presentation register, popping the
//      ticket on the final beat. CUT-THROUGH: a beat already at the head
//      channel's FIFO head is presented upstream the next cycle. One beat per
//      cycle is not a new ceiling — the SM face already takes at most one
//      inbound beat per cycle.
//
// WRITE-COMPLETION COUNTING. Avalon-MM posts writes and synthesizes no
// response (§5.6.1), so the cross-channel visibility observable at this seam
// is an outstanding-posted-write counter: one per-channel `ch_wr_complete`
// pulse input (the local harness slave models pulse it at final-beat commit;
// an AXI3 adapter would drive it from BRESP) decrements it, and an admission
// gate bounds it. Pulses may coincide across channels, so the decrement is a
// popcount over the C pulse wires and composes with the increment in the
// staged next value.
//
// THE COUNTER COUNTS ADMISSIONS, NOT DOWNSTREAM LAUNCHES, and that choice is
// load-bearing for the width. A burst is counted from the cycle its FIRST beat
// is ADMITTED into its channel's skid — the cycle the SM hands the write over,
// or the cycle a beat 0 parked in the input skid gets through — and the
// admission gate refuses a new burst while the count stands at
// MAX_OUTSTANDING_WR, so `wr_out_q` is bounded by MAX_OUTSTANDING_WR exactly
// and its $clog2(MAX_OUTSTANDING_WR+1) width is tight. Counting at the
// downstream final beat instead would leave up to C bursts in the channel
// skids uncounted at the moment the gate is tested, letting the count run to
// MAX_OUTSTANDING_WR + C - 1; counting at the face instead would let a beat 0
// taken during the stop's lag push the count past the bound. A beat 0 held by
// the gate waits in the input skid, where `idle` sees it. Admission counting
// is also the stricter drain term: a write is outstanding from the moment it
// enters a channel skid.
//
// ---------------------------------------------------------------------
// `idle` AND WHY ANDING IT INTO THE DRAIN HAS NO GAP WINDOW (I4)
//
// `idle` is a combinational AND over REGISTERED occupancy only: input skid
// empty, channel skids empty, ticket FIFO empty, write counter zero, presenter
// empty, and no write burst mid-admission. (Beat-FIFO emptiness needs no term
// of its own: a ticket is popped only at its read's LAST presented beat, so an
// empty ticket FIFO implies every returned beat has already been presented.)
//
// The ordering argument the fold rests on: every piece of traffic the SM has
// handed over is inside this module's REGISTERED state strictly before
// `sm_top`'s own drain exports can rise. `mem_bus_wrapper` stays busy — and
// `mem_transport_idle` therefore stays low — until its command or final write
// beat is accepted, and that acceptance is the very edge at which this
// module's input skid, channel skid or ticket FIFO captures it. There is no
// cycle on which the SM looks quiet and the traffic is nowhere: a beat is in
// the input skid or a channel skid from the edge it was taken, the write
// counter is non-zero from the burst's first admitted beat, and the skid
// emptying edge is the same edge that would have retired it. ANDing `idle`
// into the per-SM drain predicate is therefore a strengthening with no window
// between the two terms.
//
// ---------------------------------------------------------------------
// QUEUE SIZING (why the response side is guaranteed-accept)
//
// At most MAX_READ_IDS reads are outstanding at once (§5.3.4: read ids are
// unique while outstanding), so TICKET_DEPTH = MAX_READ_IDS is the exact
// ceiling and the ticket FIFO cannot overflow. The worst case for one
// channel's beat FIFO is EVERY outstanding read landing on that channel while
// an older ticket waits elsewhere, i.e. MAX_READ_IDS lines × LINE_BEATS beats
// with nothing popped; RESP_FIFO_LINES = MAX_READ_IDS sizes exactly to it.
// Sizing to the ceiling removes response-side backpressure entirely, which is
// also what makes the presenter trivially deadlock-free — no cross-channel
// wait exists anywhere in the response path. A smaller RESP_FIFO_LINES would
// need real response backpressure (AXI3 RREADY) and is deferred to the
// adapter era.
//
// ---------------------------------------------------------------------
// BY-CONSTRUCTION LEGALITIES (unguarded, the fifo_reg / mem_bus_wrapper
// posture — checked in the TB, not in synthesizable logic)
//
//   - THE UPSTREAM MASTER HOLDS `up_address` CONSTANT ACROSS A WRITE BURST.
//     `mem_bus_wrapper` drives `avl_address` from a command register captured
//     once per burst, so decoding the channel from the address on every beat
//     names one channel for the whole burst — which is what makes I2's
//     "a burst never straddles" a property of the map alone. (Every beat
//     carries its own address through the input skid, so the decode of a
//     parked beat is the decode of the beat the master presented.)
//   - THE UPSTREAM MASTER ISSUES NO COMMAND MID-BURST. The wrapper's engine is
//     in MBW_WRITE until the final beat is accepted, so `up_read` can never
//     interleave into a burst; a read that follows a burst's final beat may
//     stand on the live face while that beat is still parked, and strict
//     admission order keeps `up_beat_q` unambiguous.
//   - AT MOST MAX_READ_IDS READS OUTSTANDING, so the ticket FIFO is never
//     pushed while full and a beat FIFO is never pushed while full.
//   - `ch_wr_complete[c]` ONLY EVER ANSWERS A BURST THIS MODULE LAUNCHED on
//     channel c, so the write counter cannot underflow.
//   - A CHANNEL RETURNS EXACTLY LINE_BEATS BEATS PER ACCEPTED READ, IN ORDER
//     (§5.6.1 per port, applied per channel), so FIFO position attributes
//     every beat.
//
// RESET / PANIC POSTURE. Reset abandons splitter state, the same contract
// `mem_bus_wrapper` carries: legal under the one-launch-per-power-up harness
// contract, and a future persistent control plane must observe `idle` before
// relaunching.
module mem_port_splitter #(
    // Downstream channels. Power of two; 1 is legal and degenerate (the decode
    // folds to a constant and the module becomes a registered pass-through
    // with a reorder core that never reorders).
    parameter int unsigned NUM_CHANNELS = 4,

    // Channel = address[CH_SEL_LSB +: $clog2(NUM_CHANNELS)]. The default
    // 29 is the 512 MB slicing of the deployment target's channel map; a
    // simulation build sets it low enough that ordinary kernels span channels.
    parameter int unsigned CH_SEL_LSB = 29,

    // Issue-order record depth: the architectural ceiling on simultaneously
    // outstanding reads.
    parameter int unsigned TICKET_DEPTH = lsu_pkg::MAX_READ_IDS,

    // Per-channel response storage, in LINES. See the sizing argument above.
    parameter int unsigned RESP_FIFO_LINES = lsu_pkg::MAX_READ_IDS,

    // Outstanding posted write bursts admitted at once.
    parameter int unsigned MAX_OUTSTANDING_WR = 16
) (
    input  logic                                             clk,
    input  logic                                             rst_n,

    // =====================================================================
    // Upstream Avalon-MM SLAVE (§5.6.1) — the exact mirror of
    // `mem_bus_wrapper`'s master face, so the SM sees no protocol change.
    // =====================================================================
    input  logic                                             up_read,
    input  logic                                             up_write,
    input  logic [lsu_pkg::ADDR_W-1:0]                       up_address,
    input  logic [lsu_pkg::BURSTCOUNT_W-1:0]                 up_burstcount,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]                   up_writedata,
    input  logic [lsu_pkg::AVL_BE_W-1:0]                     up_byteenable,

    // Backward control out (REGISTERED backward: a flop — "the input skid
    // holds a beat" — consumed by the SM's `mem_bus_wrapper` or the link's
    // far end; asserted = this cycle's command or beat is refused and must be
    // held. Low means the beat presented this cycle IS taken.)
    output logic                                             up_waitrequest,

    // Response out (REGISTERED forward, guaranteed-accept: Avalon-MM has no
    // response-side backpressure). Driven from the presentation register.
    output logic                                             up_readdatavalid,
    output logic [lsu_pkg::AVL_DATA_W-1:0]                   up_readdata,

    // =====================================================================
    // Downstream Avalon-MM MASTER planes, one per channel (§5.6.1 each)
    // =====================================================================
    // Command outputs are functions of skid state that only advances on
    // acceptance, so every output holds stable across a stalled cycle as the
    // Avalon spec requires.
    output logic [NUM_CHANNELS-1:0]                          ch_read,
    output logic [NUM_CHANNELS-1:0]                          ch_write,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::ADDR_W-1:0]     ch_address,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::BURSTCOUNT_W-1:0] ch_burstcount,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0] ch_writedata,
    output logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_BE_W-1:0]   ch_byteenable,
    input  logic [NUM_CHANNELS-1:0]                          ch_waitrequest,
    input  logic [NUM_CHANNELS-1:0]                          ch_readdatavalid,
    input  logic [NUM_CHANNELS-1:0][lsu_pkg::AVL_DATA_W-1:0] ch_readdata,

    // Per-channel write-completion sideband in (REGISTERED forward): ONE
    // PULSE PER COMPLETED WRITE BURST. The seam an Avalon→AXI3 adapter drives
    // from BRESP; locally the harness slave models pulse it when they accept a
    // burst's final beat.
    input  logic [NUM_CHANNELS-1:0]                          ch_wr_complete,

    // =====================================================================
    // Drain observable out (COMBINATIONAL over registered occupancy, I4)
    // =====================================================================
    output logic                                             idle
);

    localparam int unsigned ADDR_W   = lsu_pkg::ADDR_W;
    localparam int unsigned DATA_W   = lsu_pkg::AVL_DATA_W;
    localparam int unsigned BE_W     = lsu_pkg::AVL_BE_W;
    localparam int unsigned BC_W     = lsu_pkg::BURSTCOUNT_W;
    localparam int unsigned BEATS    = lsu_pkg::LINE_BEATS;
    localparam int unsigned BEAT_W   = $clog2(BEATS);

    // Channel-index width. $clog2(1) is 0, which is not a legal vector width,
    // so the degenerate build carries a one-bit index that the decode below
    // ties to zero.
    localparam int unsigned SEL_BITS = $clog2(NUM_CHANNELS);
    localparam int unsigned CH_W     = (NUM_CHANNELS > 1) ? SEL_BITS : 1;

    localparam int unsigned BF_DEPTH = RESP_FIFO_LINES * BEATS;
    localparam int unsigned WR_CNT_W = $clog2(MAX_OUTSTANDING_WR + 1);

    // Width-pinned constants in the mem_bus_wrapper idiom: apostrophe casts
    // are outside the frontend-intersection subset outside constant contexts,
    // so parameters are part-selected.
    localparam int unsigned BEATS_M1 = BEATS - 1;
    localparam logic [BEAT_W-1:0]   BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0]   BEAT_LAST = BEATS_M1[BEAT_W-1:0];
    localparam logic [WR_CNT_W-1:0] WR_ONE    = {{(WR_CNT_W-1){1'b0}}, 1'b1};
    localparam logic [WR_CNT_W-1:0] WR_MAX    = MAX_OUTSTANDING_WR[WR_CNT_W-1:0];

    // ---------------------------------------------------------------------
    // Elaboration guards (soc_top's $error idiom: a violated guard fails
    // elaboration under its own name and costs nothing when it holds)
    // ---------------------------------------------------------------------
    localparam int unsigned LINE_SEL_MIN = $clog2(lsu_pkg::LINE_BYTES);

    localparam int BAD_POW2 = ((NUM_CHANNELS < 1) ||
                               ((NUM_CHANNELS & (NUM_CHANNELS - 1)) != 0)) ? 1 : 0;
    localparam int BAD_SEL_LSB  = (CH_SEL_LSB < LINE_SEL_MIN) ? 1 : 0;
    localparam int BAD_SEL_TOP  = ((CH_SEL_LSB + SEL_BITS) > ADDR_W) ? 1 : 0;
    localparam int BAD_TICKETS  = (TICKET_DEPTH < lsu_pkg::MAX_READ_IDS) ? 1 : 0;
    localparam int BAD_BF_DEPTH = (RESP_FIFO_LINES < lsu_pkg::MAX_READ_IDS) ? 1 : 0;
    localparam int BAD_WR_MAX   = ((MAX_OUTSTANDING_WR < 1) ||
                                   (MAX_OUTSTANDING_WR < NUM_CHANNELS)) ? 1 : 0;

    generate
    if (BAD_POW2 != 0) begin : g_pow2_guard
        $error("mem_port_splitter: NUM_CHANNELS must be a power of two >= 1");
    end
    if (BAD_SEL_LSB != 0) begin : g_sel_lsb_guard
        // A burst must never straddle a channel boundary (I2).
        $error("mem_port_splitter: CH_SEL_LSB must be >= $clog2(LINE_BYTES)");
    end
    if (BAD_SEL_TOP != 0) begin : g_sel_top_guard
        $error("mem_port_splitter: CH_SEL_LSB + $clog2(NUM_CHANNELS) exceeds ADDR_W");
    end
    if (BAD_TICKETS != 0) begin : g_ticket_guard
        // The sizing argument above IS the overflow guard: both FIFOs push
        // unguarded, so an under-sized ticket queue silently overflows into
        // misattributed fills — the highest-severity bug class.
        $error("mem_port_splitter: TICKET_DEPTH must be >= MAX_READ_IDS");
    end
    if (BAD_BF_DEPTH != 0) begin : g_bf_depth_guard
        // Guaranteed-accept (the deadlock-freedom argument) requires the
        // full outstanding-read ceiling per channel until real response
        // backpressure exists (the AXI3-era RREADY path).
        $error("mem_port_splitter: RESP_FIFO_LINES must be >= MAX_READ_IDS");
    end
    if (BAD_WR_MAX != 0) begin : g_wr_max_guard
        // The decrement is a popcount over NUM_CHANNELS pulses and is computed
        // in the counter's own width.
        $error("mem_port_splitter: MAX_OUTSTANDING_WR must be >= NUM_CHANNELS and >= 1");
    end
    endgenerate

    genvar gc;

    // =====================================================================
    // Request path: the input skid, the beat at hand, address decode,
    // admission, the per-channel skids
    // =====================================================================

    // The one-entry input skid behind the registered stop. Holds the beat
    // taken from the face during the stop's one-cycle lag, and is the whole
    // of `up_waitrequest`.
    logic              in_valid_q;
    logic              in_write_q;
    logic [ADDR_W-1:0] in_addr_q;
    logic [BC_W-1:0]   in_bc_q;
    logic [DATA_W-1:0] in_data_q;
    logic [BE_W-1:0]   in_be_q;

    assign up_waitrequest = in_valid_q;

    // A beat on the live face while the stop is low IS taken this cycle: it
    // either admits straight through or parks in the input skid.
    logic up_cmd;
    logic up_accept;
    assign up_cmd    = up_read || up_write;
    assign up_accept = up_cmd && !in_valid_q;

    // The beat at hand: the parked beat while there is one (strict order),
    // else the live face.
    logic              bh_valid;
    logic              bh_write;
    logic [ADDR_W-1:0] bh_addr;
    logic [BC_W-1:0]   bh_bc;
    logic [DATA_W-1:0] bh_data;
    logic [BE_W-1:0]   bh_be;

    assign bh_valid = in_valid_q || up_cmd;
    assign bh_write = in_valid_q ? in_write_q : up_write;
    assign bh_addr  = in_valid_q ? in_addr_q  : up_address;
    assign bh_bc    = in_valid_q ? in_bc_q    : up_burstcount;
    assign bh_data  = in_valid_q ? in_data_q  : up_writedata;
    assign bh_be    = in_valid_q ? in_be_q    : up_byteenable;

    // The channel-select field of the beat at hand. At NUM_CHANNELS = 1 the
    // decode is a constant, which is what keeps the degenerate build's logic
    // identical in shape.
    logic [CH_W-1:0] bh_ch;
    generate
    if (NUM_CHANNELS > 1) begin : g_ch_decode
        assign bh_ch = bh_addr[CH_SEL_LSB +: CH_W];
    end else begin : g_ch_decode_single
        assign bh_ch = '0;
    end
    endgenerate

    // One-hot of the target channel. Everything downstream selects by masking
    // with this rather than by indexing, so the degenerate single-channel
    // build needs no special case anywhere else.
    logic [NUM_CHANNELS-1:0] bh_ch_oh;
    generate
    for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_ch_oh
        localparam int unsigned GC_I  = gc;
        localparam logic [CH_W-1:0] GC_ID = GC_I[CH_W-1:0];
        assign bh_ch_oh[gc] = (bh_ch == GC_ID);
    end
    endgenerate

    logic [NUM_CHANNELS-1:0]                sk_valid_q;
    logic [NUM_CHANNELS-1:0]                sk_write_q;
    logic [NUM_CHANNELS-1:0][ADDR_W-1:0]    sk_addr_q;
    logic [NUM_CHANNELS-1:0][BC_W-1:0]      sk_bc_q;
    logic [NUM_CHANNELS-1:0][DATA_W-1:0]    sk_data_q;
    logic [NUM_CHANNELS-1:0][BE_W-1:0]      sk_be_q;

    logic [NUM_CHANNELS-1:0]                sk_accept;
    logic [NUM_CHANNELS-1:0]                sk_load;

    // Write-burst position AT ADMISSION. Only the beat at position zero is a
    // NEW burst, which is what the admission gate tests: a burst already
    // streaming must be allowed to finish (an Avalon burst cannot be
    // abandoned). Because admission order is strict, the beat at hand —
    // parked or live — is always the beat at this position.
    logic [BEAT_W-1:0]   up_beat_q;
    logic [WR_CNT_W-1:0] wr_out_q;

    logic sk_room;
    logic wr_hold;
    logic bh_admit;
    logic in_load;

    // Room in the TARGET channel's skid: it is empty, or it unloads this
    // cycle. A beat bound elsewhere is unaffected by a stalled channel.
    assign sk_room  = |(bh_ch_oh & (~sk_valid_q | sk_accept));
    assign wr_hold  = bh_write && (up_beat_q == '0) && (wr_out_q == WR_MAX);

    assign bh_admit = bh_valid && sk_room && !wr_hold;
    assign sk_load  = {NUM_CHANNELS{bh_admit}} & bh_ch_oh;
    // A live beat taken but not admitted parks; a parked beat leaves on
    // admission. The two never coincide: while the skid is occupied the live
    // face is not taken.
    assign in_load  = up_accept && !bh_admit;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            in_valid_q <= 1'b0;
            in_write_q <= 1'b0;
        end else if (in_load) begin
            in_valid_q <= 1'b1;
            in_write_q <= up_write;
        end else if (bh_admit) begin
            in_valid_q <= 1'b0;
        end
    end

    // no-reset: the input-skid payload is only consumed while in_valid_q
    // (reset above) is set, and every capture loads it in full. A capture can
    // only fire while the slot is empty, so a held entry is never overwritten.
    always_ff @(posedge clk) begin
        if (in_load) begin
            in_addr_q <= up_address;
            in_bc_q   <= up_burstcount;
            in_data_q <= up_writedata;
            in_be_q   <= up_byteenable;
        end
    end

    generate
    for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_channel
        // Command outputs: pure functions of skid state that advances only on
        // acceptance. Outside a write the data lane parks at zero and the
        // enables at all ones, both constants, exactly as mem_bus_wrapper's
        // idle command face does.
        assign ch_read[gc]       = sk_valid_q[gc] && !sk_write_q[gc];
        assign ch_write[gc]      = sk_valid_q[gc] &&  sk_write_q[gc];
        assign ch_address[gc]    = sk_addr_q[gc];
        assign ch_burstcount[gc] = sk_bc_q[gc];
        assign ch_writedata[gc]  = sk_write_q[gc] ? sk_data_q[gc] : '0;
        assign ch_byteenable[gc] = sk_write_q[gc] ? sk_be_q[gc]   : '1;
        assign sk_accept[gc]     = sk_valid_q[gc] && !ch_waitrequest[gc];

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                sk_valid_q[gc] <= 1'b0;
                sk_write_q[gc] <= 1'b0;
            end else if (sk_load[gc]) begin
                sk_valid_q[gc] <= 1'b1;
                sk_write_q[gc] <= bh_write;
            end else if (sk_accept[gc]) begin
                sk_valid_q[gc] <= 1'b0;
            end
        end

        // no-reset: the skid payload is only consumed while sk_valid_q[gc]
        // (reset above) is set, and every capture loads it in full. A load
        // can only fire when the slot is free or unloading this cycle, so a
        // held entry is never overwritten.
        always_ff @(posedge clk) begin
            if (sk_load[gc]) begin
                sk_addr_q[gc] <= bh_addr;
                sk_bc_q[gc]   <= bh_bc;
                sk_data_q[gc] <= bh_data;
                sk_be_q[gc]   <= bh_be;
            end
        end
    end
    endgenerate

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            up_beat_q <= '0;
        end else if (bh_admit && bh_write) begin
            up_beat_q <= (up_beat_q == BEAT_LAST) ? '0 : up_beat_q + BEAT_ONE;
        end
    end

    // =====================================================================
    // The issue-order record (I1)
    // =====================================================================
    logic rd_accept;
    assign rd_accept = bh_admit && !bh_write;

    logic            tk_head_valid_q;
    logic [CH_W-1:0] tk_head_data_q;
    logic            tk_full_q;
    logic            tk_pop;

    // Unread occupancy outputs; the queue's legality is by construction (the
    // header's MAX_READ_IDS ceiling), the mem_bus_wrapper pending-queue idiom.
    logic [$clog2(TICKET_DEPTH+1)-1:0] unused_tk_size_q;
    logic [$clog2(TICKET_DEPTH+1):0]   unused_tk_pushes_q;

    fifo_reg #(
        .WIDTH (CH_W),
        .DEPTH (TICKET_DEPTH)
    ) u_tickets (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (rd_accept),
        .push_data    (bh_ch),
        .head_valid_q (tk_head_valid_q),
        .head_data_q  (tk_head_data_q),
        .full_q       (tk_full_q),
        .size_q       (unused_tk_size_q),
        .pushes_q     (unused_tk_pushes_q),
        .pop          (tk_pop),
        .stall        (1'b0)
    );

    logic unused_tk_sink;
    assign unused_tk_sink = tk_full_q && (|unused_tk_size_q) && (|unused_tk_pushes_q);

    // =====================================================================
    // Per-channel beat FIFOs and the presenter
    // =====================================================================
    logic [NUM_CHANNELS-1:0]              bf_head_valid_q;
    logic [NUM_CHANNELS-1:0][DATA_W-1:0]  bf_head_data_q;
    logic [NUM_CHANNELS-1:0]              bf_pop;
    logic [NUM_CHANNELS-1:0]              hd_oh;

    generate
    for (gc = 0; gc < NUM_CHANNELS; gc++) begin : g_beats
        localparam int unsigned HC_I  = gc;
        localparam logic [CH_W-1:0] HC_ID = HC_I[CH_W-1:0];

        logic bf_full_q;
        logic [$clog2(BF_DEPTH+1)-1:0] unused_bf_size_q;
        logic [$clog2(BF_DEPTH+1):0]   unused_bf_pushes_q;

        fifo_ram #(
            .WIDTH (DATA_W),
            .DEPTH (BF_DEPTH)
        ) u_beats (
            .clk          (clk),
            .rst_n        (rst_n),
            .push         (ch_readdatavalid[gc]),
            .push_data    (ch_readdata[gc]),
            .head_valid_q (bf_head_valid_q[gc]),
            .head_data_q  (bf_head_data_q[gc]),
            .full_q       (bf_full_q),
            .size_q       (unused_bf_size_q),
            .pushes_q     (unused_bf_pushes_q),
            .pop          (bf_pop[gc]),
            .stall        (1'b0)
        );

        logic unused_bf_sink;
        assign unused_bf_sink = bf_full_q && (|unused_bf_size_q)
                                && (|unused_bf_pushes_q);

        assign hd_oh[gc] = (tk_head_data_q == HC_ID);
    end
    endgenerate

    // The presenter takes one beat per cycle from the head ticket's channel.
    // Upstream never refuses (Avalon has no response-side backpressure), so
    // there is no wait state and no cross-channel dependency: cut-through is
    // simply "the head channel has a beat".
    logic pres_take;
    assign bf_pop    = {NUM_CHANNELS{tk_head_valid_q}} & hd_oh & bf_head_valid_q;
    assign pres_take = |bf_pop;

    logic [DATA_W-1:0] pres_data;
    always_comb begin
        pres_data = '0;
        for (int unsigned i = 0; i < NUM_CHANNELS; i++) begin
            if (bf_pop[i]) begin
                pres_data = pres_data | bf_head_data_q[i];
            end
        end
    end

    logic              pres_valid_q;
    logic [DATA_W-1:0] pres_data_q;
    logic [BEAT_W-1:0] pres_beat_q;

    // The ticket retires with its read's last beat, which is also what makes
    // "ticket FIFO empty" imply "every returned beat has been presented".
    assign tk_pop = pres_take && (pres_beat_q == BEAT_LAST);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pres_valid_q <= 1'b0;
            pres_beat_q  <= '0;
        end else begin
            pres_valid_q <= pres_take;
            if (pres_take) begin
                pres_beat_q <= (pres_beat_q == BEAT_LAST) ? '0
                                                         : pres_beat_q + BEAT_ONE;
            end
        end
    end

    // no-reset: pres_data_q is only consumed when pres_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (pres_take) begin
            pres_data_q <= pres_data;
        end
    end

    assign up_readdatavalid = pres_valid_q;
    assign up_readdata      = pres_data_q;

    // =====================================================================
    // Outstanding posted writes
    // =====================================================================
    logic wr_admit;
    assign wr_admit = bh_admit && bh_write && (up_beat_q == '0);

    // Completion pulses may coincide across channels, so the decrement is a
    // popcount. The guard above keeps MAX_OUTSTANDING_WR >= NUM_CHANNELS, so
    // the sum is representable in the counter's own width.
    logic [WR_CNT_W-1:0] wr_dec;
    always_comb begin
        wr_dec = '0;
        for (int unsigned i = 0; i < NUM_CHANNELS; i++) begin
            if (ch_wr_complete[i]) begin
                wr_dec = wr_dec + WR_ONE;
            end
        end
    end

    // Same-cycle increment and decrement compose in the staged next value.
    // The true count never leaves [0, MAX_OUTSTANDING_WR] — the gate bounds it
    // above and the by-construction legality above bounds it below — so the
    // modular arithmetic is exact.
    logic [WR_CNT_W-1:0] wr_out_d;
    always_comb begin
        wr_out_d = wr_out_q - wr_dec;
        if (wr_admit) begin
            wr_out_d = wr_out_d + WR_ONE;
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_out_q <= '0;
        end else begin
            wr_out_q <= wr_out_d;
        end
    end

    // =====================================================================
    // The drain observable (I4) — combinational over registered state only
    // =====================================================================
    assign idle = !in_valid_q && (sk_valid_q == '0) && !tk_head_valid_q
                  && (wr_out_q == '0) && !pres_valid_q && (up_beat_q == '0);

endmodule
