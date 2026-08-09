// mem_bus_wrapper — the SM-side ↔ Avalon-MM protocol wrapper for external
// memory (spec §5.6 signal table, §5.6.1 f2h_sdram attach contract). The one
// module that speaks the bus protocol: swapping it (e.g. to AXI4) leaves
// every SM-internal module untouched.
//
// NO SIM COUNTERPART. The C++ simulator's backends chunk lines internally
// (spec §5.6 "Simulator memory backends"); nothing in the timing model
// mirrors this module, so its L2/L3 reference is the documented §5.6.1
// contract itself, exercised by the TB's Avalon slave model — the same
// posture as an rtl/prim/ wrapper's artifact-4 semantics.
//
// WHAT IT DOES. One request engine, serialized (the Avalon-MM protocol on
// this port cannot post read and write transactions concurrently — TRM
// table 11-15 note): a write request plays as one LINE_BEATS-beat burst of
// AVL_DATA_W, each beat carrying ITS OWN byte enables and sourced beat by
// beat from the transport's write-queue head; a read request is one
// burst-read command whose id is pushed into an in-order pending queue. Read
// data returns on readdatavalid strictly in issue order (§5.6.1: the MPFE
// restores per-port order), so a returning beat is attributed by beat-counting
// against the queue's head — no tag matching. Writes are POSTED: Avalon-MM has
// no write response and this wrapper synthesizes none (§5.6.1).
//
// A LINE IS NEVER ASSEMBLED HERE. Each accepted `readdatavalid` beat is
// presented on its own as {valid, id, beat index, AVL_DATA_W data} — four
// presentations per line, in beat order — and the wrapper holds no
// accumulation register. The consumer (the L1's fill staging, spec §5.3.1)
// stores beats where they are going anyway, so assembling a whole line here
// would be a second copy of storage that exists downstream.
//
// ---------------------------------------------------------------------
// THE PORT CONTRACT FOR MASKED WRITE BURSTS (documented semantics, sourced —
// the rtl/prim/ artifact-4 posture applied to an attach rather than a
// primitive)
//
// Every write burst this wrapper issues is a MASKED whole-line burst: four
// beats, each driving the record's own 32-bit `byteenable`, with untouched
// beats fully masked. That is normative, not an optimization — a
// written-around store miss (spec §5.3) sends only the bytes its lanes named,
// so a whole-line-enables-only write path cannot express the design's dominant
// store form. Four claims carry it, each with its source:
//
//   - PER-BEAT BYTE ENABLES ARE LEGAL IN AN AVALON BURST. "The functionality
//     of the byteenable signal is the same for bursting and non-bursting
//     slaves... The byteenables can change for different words of the burst",
//     and "A burst master writing partial words can use the byteenable signal
//     to identify the data being written." (Avalon Interface Specifications,
//     "Write Bursts".)
//   - AN ALL-ZERO BEAT IS LEGAL. "Writes with byteenable signals being all 0's
//     are simply passed on to the Avalon-MM agent as valid transactions."
//     (Avalon Interface Specifications, ID 683091, byteenable signal role.)
//   - THE f2h_sdram PORT TAKES THEM AND CHARGES NOTHING. Cyclone V HPS TRM
//     (cv_5v4 2014.12.15) ch. 11 "SDRAM Controller Subsystem", tables 11-15 /
//     11-16: 256-bit `writedata` with a 32-bit `byteenable`, "Byte enables for
//     each write byte lane", with no pattern restriction; without controller
//     ECC, "byte-writes have no performance impact" — the DDR3's DM pins do
//     the masking, so there is no read-modify-write and no beat beyond the
//     four the burst already occupies.
//   - SAME-ADDRESS ORDERING CLOSES AT THE PORT, WHICH IS WHY THERE IS ONE
//     PORT. "Operation ordering is defined and enforced within a port, but not
//     between ports. All transactions received on a single port for
//     overlapping addresses execute in order." (TRM ch. 11, "MPFE Operation
//     Ordering".) §5.4's store→load guarantee is closed by the transport's
//     read-ordering screen plus this sentence and nothing else, so ALL L1
//     external traffic — both read requesters and the write path — MUST stay
//     on this one f2h_sdram port. Splitting reads and writes across two ports
//     would void the rule and the guarantee with it.
//
// RESIDUAL AMBIGUITY, STATED RATHER THAN RESOLVED. The Avalon specification's
// general `byteenable` table also RECOMMENDS contiguous power-of-two patterns
// for interconnect compatibility. The MPFE's own ports accept AXI (arbitrary
// `wstrb`, all-zero included) through the same write datapath and the TRM
// states no pattern restriction, so arbitrary masks are taken as supported on
// a directly attached port. The physical confirmation is a board-level litmus
// at integration; the fallback if it fails is per-touched-run bursts with
// variable `burstcount`, which is a change local to this wrapper.
//
// CHANNEL CONTRACTS (timing_discipline.md classification in the port list):
//   - req_*: REGISTERED forward from the producer; combinational backward
//     req_stall (asserted = blocking, the standard polarity; the spec table's
//     mem_req_ready is its complement) and combinational backward
//     wr_beat_taken (asserted = this cycle's write beat was accepted). A
//     stalled producer holds the request; a producer whose beat was not taken
//     holds the beat.
//   - resp_*: REGISTERED forward, GUARANTEED-ACCEPT — no backward wire
//     exists, matching the sim contract (responses land in consumer-side
//     storage sized to the architectural in-flight ceiling of MAX_READ_IDS
//     reads). The generation rate makes it safe at the source: the port
//     returns at most one beat per cycle and at most LINE_BEATS beats per
//     outstanding read, so a consumer sized to the id ceiling times the line
//     beat count can never be presented a beat it has no room for.
//   - avl_*: the f2h_sdram Avalon-MM port (§5.6.1). Command outputs are
//     functions of registered state that only advances on !avl_waitrequest,
//     and the write beat is a producer register that only advances on
//     wr_beat_taken, so every output holds stable across stalled cycles as
//     the Avalon spec requires.
//
// POWER-OF-CONSTRUCTION LEGALITIES (unguarded, like fifo_reg's):
//   - req_addr_q is LINE_BYTES-aligned (low 7 bits zero) — the L1/transport
//     side only produces line addresses.
//   - A write producer holds req_valid_q, req_addr_q and the presented beat
//     from the cycle the burst is captured until its final beat is accepted.
//   - At most MAX_READ_IDS reads outstanding (ids are unique by §5.3.4), so
//     the pending-id queue cannot overflow and readdatavalid never arrives
//     with an empty queue.
module mem_bus_wrapper (
    input  logic                            clk,
    input  logic                            rst_n,

    // SM-side request in (REGISTERED forward: producer's flop outputs).
    // On a write, req_wdata_q / req_wbe_q carry ONE BEAT of the burst.
    input  logic                            req_valid_q,
    input  logic                            req_write_q,
    input  logic [lsu_pkg::ADDR_W-1:0]      req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]    req_id_q,     // reads only
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  req_wdata_q,  // writes only
    input  logic [lsu_pkg::AVL_BE_W-1:0]    req_wbe_q,    // writes only

    // Backward control out (COMBINATIONAL: producer = this wrapper,
    // consumer = the SM-side transport; asserted = blocking, i.e. no new
    // request may be captured this cycle).
    output logic                            req_stall,

    // Backward control out (COMBINATIONAL: producer = this wrapper,
    // consumer = the SM-side transport; asserted = the presented write beat
    // was accepted on the bus this cycle, so the producer may advance).
    output logic                            wr_beat_taken,

    // SM-side read response out (REGISTERED forward, guaranteed-accept). ONE
    // BEAT per presentation: `resp_beat_idx_q` names the beat's quarter of the
    // line, and the LINE_BEATS beats of one read are presented in ascending
    // index order under one id (§5.6.1 in-order returns).
    output logic                            resp_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]    resp_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  resp_data_q,

    // Avalon-MM master (the f2h_sdram bidirectional port, §5.6.1).
    output logic                            avl_read,
    output logic                            avl_write,
    output logic [lsu_pkg::ADDR_W-1:0]      avl_address,
    output logic [lsu_pkg::BURSTCOUNT_W-1:0] avl_burstcount,
    output logic [lsu_pkg::AVL_DATA_W-1:0]  avl_writedata,
    output logic [lsu_pkg::AVL_BE_W-1:0]    avl_byteenable,
    input  logic                            avl_waitrequest,
    input  logic                            avl_readdatavalid,
    input  logic [lsu_pkg::AVL_DATA_W-1:0]  avl_readdata
);

    localparam int unsigned BEATS      = lsu_pkg::LINE_BEATS;
    localparam int unsigned BEAT_W     = $clog2(BEATS);
    localparam int unsigned ID_W       = lsu_pkg::MEM_ID_W;
    localparam int unsigned MAX_READS  = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned BC_W       = lsu_pkg::BURSTCOUNT_W;

    // Width-pinned constants in the fifo_reg idiom: apostrophe casts are
    // outside the frontend-intersection subset (rtl_coding_standard.md
    // § The subset is pinned empirically), so parameters are part-selected.
    localparam int unsigned BEATS_M1 = BEATS - 1;
    localparam logic [BEAT_W-1:0] BEAT_ONE  = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0] BEAT_LAST = BEATS_M1[BEAT_W-1:0];
    localparam logic [BC_W-1:0]   BC_BEATS  = BEATS[BC_W-1:0];

    typedef enum logic [1:0] {
        MBW_IDLE,
        MBW_READ,   // one burst-read command held until accepted
        MBW_WRITE   // BEATS write beats, each held until accepted
    } mbw_state_e;

    // -----------------------------------------------------------------
    // Request engine
    // -----------------------------------------------------------------
    mbw_state_e                 state_q;
    logic [BEAT_W-1:0]          wr_beat_q;

    logic                       cmd_accept;   // this cycle's command beat is taken
    logic                       rd_issued;    // read command accepted this cycle

    assign req_stall     = (state_q != MBW_IDLE);
    assign cmd_accept    = !avl_waitrequest;
    assign rd_issued     = (state_q == MBW_READ) && cmd_accept;
    assign wr_beat_taken = (state_q == MBW_WRITE) && cmd_accept;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state_q   <= MBW_IDLE;
            wr_beat_q <= '0;
        end else begin
            case (state_q)
                MBW_IDLE: begin
                    wr_beat_q <= '0;
                    if (req_valid_q) begin
                        state_q <= req_write_q ? MBW_WRITE : MBW_READ;
                    end
                end
                MBW_READ: begin
                    if (cmd_accept) begin
                        state_q <= MBW_IDLE;
                    end
                end
                MBW_WRITE: begin
                    if (cmd_accept) begin
                        if (wr_beat_q == BEAT_LAST) begin
                            state_q <= MBW_IDLE;
                        end else begin
                            wr_beat_q <= wr_beat_q + BEAT_ONE;
                        end
                    end
                end
                default: state_q <= MBW_IDLE;
            endcase
        end
    end

    // The captured command header. addr/write are consumed by the Avalon
    // command outputs; id by the pending queue push. THE WRITE PAYLOAD IS NOT
    // CAPTURED — the producer holds the burst and presents one beat at a time,
    // which is what keeps a whole line from being registered twice.
    // no-reset: cmd_addr_q / cmd_id_q are only consumed while state_q (reset)
    // is in MBW_READ / MBW_WRITE, which is only reachable through the
    // capturing accept.
    logic [lsu_pkg::ADDR_W-1:0] cmd_addr_q;
    logic [ID_W-1:0]            cmd_id_q;

    always_ff @(posedge clk) begin
        if ((state_q == MBW_IDLE) && req_valid_q) begin
            cmd_addr_q <= req_addr_q;
            cmd_id_q   <= req_id_q;
        end
    end

    // Avalon command outputs: pure functions of state that advances only on
    // !avl_waitrequest, satisfying the hold-while-stalled rule structurally.
    // The write beat and its enables come straight off the producer's beat
    // register, which advances on the same acceptance — and BOTH are
    // state-qualified: the producer may reload its beat register while a held
    // READ command sits on the bus (a write taken behind a stalled read), and
    // an unqualified pass-through would change `avl_writedata` under the hold
    // rule. Outside MBW_WRITE the data lane parks at zero and the enables at
    // all-ones, both constants.
    assign avl_read       = (state_q == MBW_READ);
    assign avl_write      = (state_q == MBW_WRITE);
    assign avl_address    = cmd_addr_q;
    assign avl_burstcount = BC_BEATS;
    assign avl_writedata  = (state_q == MBW_WRITE) ? req_wdata_q : '0;
    assign avl_byteenable = (state_q == MBW_WRITE) ? req_wbe_q : '1;

    // -----------------------------------------------------------------
    // Pending-read-id queue (in-order returns, §5.6.1)
    // -----------------------------------------------------------------
    logic             pend_head_valid_q;
    logic [ID_W-1:0]  pend_head_id_q;
    logic             pend_full_q;
    logic             rd_last_beat;

    // Unread occupancy outputs; the queue's legality is by construction
    // (header note: ids are unique, so occupancy <= MAX_READS).
    logic [$clog2(MAX_READS+1)-1:0] unused_pend_size_q;
    logic [$clog2(MAX_READS+1):0]   unused_pend_pushes_q;

    fifo_reg #(
        .WIDTH (ID_W),
        .DEPTH (MAX_READS)
    ) u_pend_ids (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (rd_issued),
        .push_data    (cmd_id_q),
        .head_valid_q (pend_head_valid_q),
        .head_data_q  (pend_head_id_q),
        .full_q       (pend_full_q),
        .size_q       (unused_pend_size_q),
        .pushes_q     (unused_pend_pushes_q),
        .pop          (rd_last_beat),
        .stall        (1'b0)
    );

    logic unused_pend_sink;
    assign unused_pend_sink = pend_full_q && pend_head_valid_q
                              && (|unused_pend_size_q) && (|unused_pend_pushes_q);

    // -----------------------------------------------------------------
    // Read-return beat presentation
    // -----------------------------------------------------------------
    // Beats of the oldest outstanding line arrive in order (possibly with
    // gaps, possibly interleaved with an ongoing write burst — the return
    // path is independent of the request engine). The beat counter is the
    // whole attribution mechanism: it names the beat's quarter and, at
    // BEAT_LAST, retires the pending id. Nothing accumulates.
    logic [BEAT_W-1:0]          rd_beat_q;

    assign rd_last_beat = avl_readdatavalid && (rd_beat_q == BEAT_LAST);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd_beat_q         <= '0;
            resp_beat_valid_q <= 1'b0;
        end else begin
            resp_beat_valid_q <= avl_readdatavalid;
            if (avl_readdatavalid) begin
                rd_beat_q <= rd_last_beat ? '0 : rd_beat_q + BEAT_ONE;
            end
        end
    end

    // no-reset: the beat payload is only consumed when resp_beat_valid_q
    // (reset) is set, and every presented beat loads it in full. The id comes
    // off the pending queue's head, which is popped by the LAST beat and so
    // still names this line on every beat of it.
    always_ff @(posedge clk) begin
        if (avl_readdatavalid) begin
            resp_data_q     <= avl_readdata;
            resp_id_q       <= pend_head_id_q;
            resp_beat_idx_q <= rd_beat_q;
        end
    end

endmodule
