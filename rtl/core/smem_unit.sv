// smem_unit — the SM-facing shared-memory scratchpad (spec §5.7). It owns the
// storage (one smem_bank_array), the SIMT decoupling FIFO (one rtl/common
// fifo_reg), the routability detector and the two butterfly networks that
// route one queued warp access to the banks, the word-serial drain that
// serializes an access the networks cannot route in one cycle, and the two
// port-grant gates that hand the banks to the tensor streamer and the copy
// engine.
//
// Sim mirror: SharedMemoryUnit (sim timing/shared_memory_unit.{h,cpp}) together
// with the cross-stage shared_mem_fifo_ it pops from —
// timing_discipline.md rows 20 (the FIFO + writeback edge), 21(a) (the
// streamer's read-port ownership handshake) and 25 (the copy engine's
// write-port mirror). The cycle schedule below is that object's, derived from
// its evaluate()/commit() rather than restated from the spec, because the spec
// fixes the OCCUPANCY and the sim fixes where in the occupancy each observable
// edge lands.
//
// ---------------------------------------------------------------------
// THE ONE UNIT IN THE TREE WITH NO `stall` PORT
//
// The scratchpad is STRUCTURALLY EXEMPT from the global writeback-stall freeze
// every other unit honors (spec §4.7's exemption bullet and §5.7's writeback
// path; timing_discipline.md rows 16 and 20). The BRAM read pipeline is
// physically independent of the GPRF write port, so a stall asserted because
// the gather buffer preempted some other unit's writeback must not freeze this
// unit's drain, its FIFO pops, or its x0-drop accounting. Every one of this
// module's registers therefore ticks on every cycle, and the module deliberately
// has no tick_en.
//
// The unit's ONLY hold is loser-holds against the global gather buffer: while
// wb_valid_q is set and wb_take is low, the result buffer re-presents and the
// occupancy is held, so the access retires on the first cycle the arbiter picks
// it. wb_take is a pure-read consume and is legal on ANY cycle, including a
// globally stalled one.
//
// Freeze safety is a PRODUCER-side obligation on all three input edges, not a
// gate here: the AGU gates fifo_push, the streamer gates strm_rd_en /
// strm_acquire, and the copy engine gates its write enable / eng_acquire, each
// on its own tick enable. A stall gate here would be a silent-entry-loss bug of
// the exact shape the sim's commit() comment names: the FIFO's commit is
// ungated, so a stall-gated consumer withdraws its own state update while the
// pop it staged still applies to the queue — the entry vanishes with no
// diagnostic. That asymmetry is the whole hazard; the exemption is not to be
// "fixed" by adding a stall port.
//
// ---------------------------------------------------------------------
// FAST AND SLOW, AND WHAT SETS THE OCCUPANCY
//
// An access is FAST when its lane->bank mapping lies in the per-bit XOR/force
// family the butterflies realize — and, for a load, when its active lanes lie
// in one bank row, because the read side drives a single shared row address.
// smem_route_detect decides that once, at the FIFO's input, and the verdict
// rides the queued record; the detector's cone therefore never sits in the
// bank-access path. A fast access occupies ONE bank cycle.
//
// A SLOW access runs the same datapath serially: smem_serial_drain elects one
// DISTINCT WORD per cycle, the read butterfly runs in duplicate mode so every
// same-word lane captures the one bank word, and the write butterfly runs in
// XOR mode to route the winning lane onto the elected bank. The election cone
// is too deep to reach the banks in its own cycle at 150 MHz, so its outputs
// are REGISTERED and the bank access runs one cycle later (the DELIVERY
// stage); elections themselves still run back to back, one distinct word per
// cycle. A slow access's occupancy is therefore its distinct-word count W
// plus the one delivery cycle its last election needs to land.
//
// So n = fast ? 1 : W + 1, on top of shared_mem_bram_latency_cycles. The +1
// applies to loads and stores alike — a store's last write is accepted one
// cycle before its occupancy ends — so fast/slow is the only schedule fork.
//
// ---------------------------------------------------------------------
// THE SCHEDULE (single in-flight; cycle-for-cycle equal to the sim)
//
// Let t be the cycle a pop fires and n the access's service-cycle count above.
// The spec charges an occupancy of shared_mem_bram_latency_cycles + n; the
// default of 1 is STRUCTURAL here — the capture stage below IS that cycle, so a
// different BRAM latency needs another pipeline stage, not a parameter.
//
//   t        pop fires: fifo_head_valid_q && !busy_q && the head's grant gate
//            passes. The FIFO pop and the pending latch happen at this edge;
//            residual_q <= active_mask. busy_q is still LOW during t — which is
//            what leaves the same-cycle acquisition race for the two acquire
//            wires to close (see OWNERSHIP below).
//   t+1..t+n the service window. A FAST access issues its one bank access in
//            t+1 and is done serving. A SLOW access runs its elections in
//            t+1..t+W (residual_q <= residual_q & ~serve empties in exactly W
//            steps) and each election's bank access issues one cycle later,
//            off the delivery registers, in t+2..t+W+1 — the last delivery IS
//            cycle t+n, which is what makes n = W + 1 the service count.
//   ..t+n+1  capture, one cycle behind each bank access (t+2 for a fast
//            access, t+3..t+n+1 for a slow one): the banks present the step's
//            words on rd_data_q, and each retired lane's word is routed
//            through the read butterfly into its result slot. A SHST has no
//            capture work; the stage is its BRAM-latency cycle all the same,
//            which is what keeps the store and load occupancies identical.
//   t+n+1    the last capture. busy_q clears here for a SHST or an x0-destined
//            SHLD; for a SHLD with dest != 0 wb_valid_q sets here instead and
//            busy_q is held.
//   t+n+2    first cycle wb_valid_q reads high — exactly where the sim's
//            current_has_result() first reads true, and also the earliest a
//            SHST's or x0 SHLD's successor may pop. Derivation from the sim's
//            Reg semantics: the pop is staged at t through the ungated
//            cross-stage FIFO commit, so busy_ and the countdown (armed at
//            1 + n) are committed from t+1; the countdown is decremented once
//            per evaluate from t+1 onward, so the evaluate at t+1+n is the one
//            that reaches zero, and it populates the result buffer in that
//            same evaluate. Both commit on that edge, hence both are first
//            READ at t+n+2.
//
// A SHLD with dest != 0 holds busy_q (and therefore strm_port_busy_q) until the
// cycle wb_take fires; the successor pops the cycle after that.
//
// ---------------------------------------------------------------------
// OWNERSHIP (spec §5.7, absolute priority to the streamer and the engine)
//
// Both handshakes are the same shape with the roles swapped, and both live on
// the REQUESTER's side — this unit holds no grant register. What it exposes is
// the committed port-busy predicate the requester reads before acquiring, and
// what it consumes is the requester's committed grant ORed with its
// COMBINATIONAL acquire wire:
//
//   - A head SHLD does not pop while strm_owned_q || strm_acquire.
//   - A head SHST does not pop while eng_owned_q  || eng_acquire.
//   - strm_port_busy_q   = an in-flight LOAD, INCLUDING a drained result still
//                          held for the arbiter (busy_q outlives the drain).
//   - eng_wr_port_busy_q = an in-flight STORE mid-drain.
//
// The acquire wires exist because two committed-state reads alone leave a
// one-cycle race: on the cycle a requester observes the port free and stages
// its grant, this unit's committed read of that grant is still false and it
// could pop into the same port. ORing the acquire wire resolves the tie in the
// requester's favor. The FIFO is in-order with no bypass, so a blocked head
// holds back everything queued behind it, both ways.
//
// ---------------------------------------------------------------------
// TWO NETWORKS, ONE DIRECTION EACH
//
// The read network routes 32 bank words out to 32 lanes (32 b of payload); the
// write network routes 32 lane records in to 32 banks (a record is a store
// word, its bank row and a valid bit). They are separate instances rather than
// one shared bidirectional network because their payloads differ in width and
// in merge semantics — the write side must collapse duplicate lanes onto one
// bank and pick a winner, the read side must duplicate one bank word onto many
// lanes. Only one of them is ever live for a SIMT access: the direction is
// fixed for the access's whole occupancy by pend_is_load_q.
//
// THE DUPLICATE-STORE WINNER IS THE NETWORK'S. Every lane merged onto a bank
// shares the elected word, so they all address one location and only their data
// differs: the functional model applies a warp's stores in ASCENDING lane
// order, so the last write standing is the highest-indexed merged lane's — the
// golden-model behavior this datapath reproduces. butterfly_net's merge stages pick their HI source first, and its
// stages run low position bit first, which delivers exactly that lane — no
// separate election, no 32:1 data mux. The two conventions are one decision;
// see that module's header.
//
// The banks are simple-dual-port, so the two grants are independent: a SHST
// drains on the write ports through a stream, a SHLD drains on the read ports
// through an engine row write. Only the single-port fallback
// (shared_mem_dual_port = false) would couple them, and it is out of RTL scope
// — there is no parameter for it here.
//
// WHY THE BANK PORT MUXES NEED NO ARBITRATION. Each is a 2:1 select on the
// external requester's enable, and the two sources are exclusive BY PROTOCOL,
// not by priority logic:
//   - Read: the streamer acquires only when !strm_port_busy_q, and a load pops
//     only when the grant is neither held nor being acquired — so a streamer
//     read cycle and a SHLD service cycle cannot coexist. A SHST during a
//     stream is real and concurrent, but it touches only the write ports, which
//     is also what lets the streamer's frozen fill rely on rd_data_q holding
//     across a stall: nothing this unit does inside a stream window disturbs it.
//   - Write: symmetrically, the engine acquires only when !eng_wr_port_busy_q
//     and a store pops only outside the engine's grant window.
// Both are SVA obligations rather than hardware.
//
// The engine's write enable is NOT re-gated on eng_owned_q here. Spec §5.7 has
// the engine write only under its committed grant, and the engine's edge
// arrives already gated; re-gating would add a term to the write-enable path
// without changing any legal behavior. The requirement is an input contract for
// the driver's SVA assumption, not logic.
//
// ---------------------------------------------------------------------
// RANGE, MASKING AND THE NO-FAULT PATH (spec §5.7)
//
// SIMT lane addresses are full 32-bit byte addresses, so out-of-range is real
// on that path: an out-of-range lane still participates in the routability
// verdict and in the distinct-word count (which is what keeps n bit-exact
// against the sim, whose helpers are defined on full word indices), but its
// bank access is suppressed — a load lane's result is forced to zero, a store
// lane is dropped by clearing its record's valid bit. Low-two-bit masking is
// inherent: a lane's word index is its address bits [31:2], so a misaligned
// address maps to its containing word with no fault, exactly as the spec's
// carve-out requires.
//
// The streamer and engine address ports are ADDR_W wide, which spans the
// scratchpad exactly (2^15 bytes = SIZE_WORDS * 4). Out-of-range is therefore
// structurally impossible on those two edges and no range check exists for
// them — the width discharges the clamp rule rather than logic doing it.
//
// INPUT CONTRACTS, unguarded (each an SVA assumption on the driver):
//   - fifo_entry.active_mask is NON-ZERO (spec §2.6, which the functional model
//     guarantees for any executing instruction). A zero mask would leave the
//     residual empty, so no service cycle would ever run and the occupancy
//     would never end — the same non-termination the sim asserts against.
//   - fifo_push while fifo_full_q, and wb_take while !wb_valid_q, are illegal.
//   - strm_acquire is asserted only when !strm_port_busy_q; eng_acquire only
//     when !eng_wr_port_busy_q; strm_rd_en only under the streamer's grant and
//     the engine's write enable only under the engine's grant. The two enable
//     clauses are what makes the port-mux exclusivity argument above sound: an
//     enable outside its grant window would silently preempt an in-flight
//     service cycle.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module smem_unit #(
    // How the copy engine reaches the bank write ports (spec §5.7 / §4.6.2).
    //   1: it is a CLIENT of the write network — it presents per-source-slot
    //      records and its own network controls, which enter through a 2:1
    //      input mux, and every bank write in the unit is then a delivered
    //      record. Its TILE rows are in-family by descriptor legality.
    //   0: it drives the bank write ports directly through a 2:1 port mux and
    //      the write network stays SIMT-only.
    // Exclusivity with a draining SHST is the grant protocol's either way — an
    // input contract, not an arbiter.
    parameter bit ENG_WRITE_CLIENT = 1'b1
) (
    input  logic                                              clk,
    input  logic                                              rst_n,

    // ---- SIMT push edge (REGISTERED forward: the AGU's flop outputs) -------
    // fifo_push while fifo_full_q is ILLEGAL (the fifo_reg contract, carried
    // up unguarded). fifo_size_q is the scheduler's occupancy gate.
    input  logic                                              fifo_push,
    input  smem_pkg::smem_fifo_entry_t                        fifo_entry,
    output logic                                              fifo_full_q,
    output logic [$clog2(smem_pkg::FIFO_DEPTH+1)-1:0]         fifo_size_q,

    // ---- writeback edge out (REGISTERED forward, loser-holds) --------------
    // A completed SHLD (dest != 0) presents here and HOLDS until wb_take. The
    // warp/dest/data lines are qualified by wb_valid_q.
    output logic                                              wb_valid_q,
    output logic [smem_pkg::WARP_W-1:0]                       wb_warp_q,
    output logic [smem_pkg::DEST_W-1:0]                       wb_dest_q,
    output logic [smem_pkg::LANES*smem_pkg::WORD_W-1:0]       wb_data_q,

    // Backward control in (COMBINATIONAL: producer = the writeback arbiter,
    // consumer = this unit). A pure-read consume, legal on any cycle including
    // a globally stalled one; illegal while !wb_valid_q.
    input  logic                                              wb_take,

    // ---- tensor-streamer read edge (spec §5.7, row 21(a)) -----------------
    // The exact flip of tensor_stage's scratchpad port group. rd_en/rd_addr are
    // the synchronous-RAM address-port shape (COMBINATIONAL forward, captured
    // by the banks at the end of the cycle); rd_data_q is the addressed bank
    // row one cycle later, straight off the bank array with no logic in between.
    // UNUSEDSIGNAL waiver: both external address ports name a whole bank ROW,
    // so their low ROW_LSB bits are the within-row offset the row decode
    // deliberately discards.
    input  logic                                              strm_rd_en,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [smem_pkg::ADDR_W-1:0]                       strm_rd_addr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [smem_pkg::BANK_ROW_BITS-1:0]                strm_rd_data_q,

    // Grant in (REGISTERED forward: the streamer's committed grant register)
    // plus its COMBINATIONAL backward acquire wire; port-busy out (REGISTERED:
    // a zero-logic function of this unit's committed state — see the note
    // above the assignment).
    input  logic                                              strm_owned_q,
    input  logic                                              strm_acquire,
    output logic                                              strm_port_busy_q,

    // ---- copy-engine write edge (spec §5.7, row 25) -----------------------
    // BOTH port groups are declared whatever ENG_WRITE_CLIENT says; the
    // parameter selects which one is wired, and the other's UNUSEDSIGNAL
    // waiver names it. Driving either outside the engine's committed grant is
    // ILLEGAL (see the header) — an input contract, not a gate.
    //
    // Client group (ENG_WRITE_CLIENT = 1): eng_cl_rec is in SOURCE-SLOT order,
    // slot s at [s*WREC_W +: WREC_W], each record {valid, row, data} as
    // smem_pkg packs it; eng_cl_mode / eng_cl_value are the write network's
    // per-stage controls, from the engine's walker state. No waiver: every
    // signal in this group is referenced in both parameter builds (the client
    // select folds to a constant when the dedicated form is built).
    input  logic                                              eng_cl_en,
    input  logic [smem_pkg::BANKS*smem_pkg::WREC_W-1:0]       eng_cl_rec,
    input  logic [smem_pkg::BANK_SEL_W-1:0]                   eng_cl_mode,
    input  logic [smem_pkg::BANK_SEL_W-1:0]                   eng_cl_value,
    // Dedicated group (ENG_WRITE_CLIENT = 0): eng_wr_addr is the byte base of
    // one bank-row group; eng_wr_mask carries the per-word valids and
    // eng_wr_data the words, bank b at [b*32 +: 32].
    // UNUSEDSIGNAL waiver, this group only: the client build leaves all four
    // unread (its generate arm is not elaborated), and the dedicated build
    // still discards eng_wr_addr's low ROW_LSB bits (the within-row offset the
    // row decode drops, as on strm_rd_addr).
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                              eng_wr_en,
    input  logic [smem_pkg::ADDR_W-1:0]                       eng_wr_addr,
    input  logic [smem_pkg::BANKS-1:0]                        eng_wr_mask,
    input  logic [smem_pkg::BANK_ROW_BITS-1:0]                eng_wr_data,
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic                                              eng_owned_q,
    input  logic                                              eng_acquire,
    output logic                                              eng_wr_port_busy_q,

    // ---- BARRIER-release visibility (spec §5.7 Synchronization) -----------
    // REGISTERED: no SIMT store is queued or draining toward the banks. The
    // §5.7 RTL note makes barrier release conditional on this; the AND into the
    // release belongs to the scheduler. Deliberately CONSERVATIVE — any queued
    // entry counts as not-quiescent, because the in-order FIFO can hide stores
    // behind a blocked load head.
    output logic                                              store_path_quiescent_q
);

    localparam int LANES      = smem_pkg::LANES;           // 32
    localparam int BANKS      = smem_pkg::BANKS;           // 32
    localparam int WORD_W     = smem_pkg::WORD_W;          // 32
    localparam int WIDX_W     = smem_pkg::WORD_IDX_W;      // 30
    localparam int ROW_W      = smem_pkg::BANK_ROW_W;      // 8
    localparam int SEL_W      = smem_pkg::BANK_SEL_W;      // 5
    localparam int ADDR_W     = smem_pkg::ADDR_W;          // 15
    localparam int WARP_W     = smem_pkg::WARP_W;          // 3
    localparam int DEST_W     = smem_pkg::DEST_W;          // 5
    localparam int ENTRY_W    = smem_pkg::FIFO_ENTRY_W;    // 2089
    localparam int CTRL_W     = smem_pkg::ROUTE_CTRL_W;    // 20
    localparam int FIFO_W     = smem_pkg::FIFO_REC_W;      // 2109
    localparam int FIFO_D     = smem_pkg::FIFO_DEPTH;      // 4
    localparam int STAGES     = smem_pkg::NET_STAGES;      // 5
    localparam int WREC_W     = smem_pkg::WREC_W;          // 41
    localparam int WREC_ROW   = smem_pkg::WREC_ROW_LSB;    // 32
    localparam int WREC_DATA  = smem_pkg::WREC_DATA_LSB;   // 0
    localparam int WREC_VALID = smem_pkg::WREC_VALID_BIT;  // 40

    // Word-index split at the scratchpad boundary (one home: smem_pkg, next
    // to OOB_BYTES).
    localparam int WORD_IN_W  = smem_pkg::WORD_IN_W;       // 13
    localparam int WORD_OOB_W = smem_pkg::WORD_OOB_W;      // 17
    // Bank-row field of a scratchpad byte address: addr[ADDR_W-1 -: ROW_W].
    localparam int ROW_LSB    = ADDR_W - ROW_W;            // 7

    // Both networks are square, so a lane id and a bank id must be the same
    // thing. Static assert idiom: an instance of a module that does not exist,
    // so a violated guard fails elaboration under the assertion's NAME
    // (Verilator MODMISSING, Quartus error 12006) and costs nothing when it
    // holds.
    genvar gl;
    genvar gb;
    generate
    if (LANES != BANKS) begin : g_net_guard
        smem_unit_lanes_and_banks_must_be_equal u_static_assert ();
    end
    endgenerate

    // =====================================================================
    // The routability detector, at the queue's INPUT
    // =====================================================================
    // The verdict is computed once per access and rides the queued record, so
    // nothing in the bank-access path waits on this cone. It lives in its own
    // module so it can migrate to the real AGU stage when one exists.
    logic [LANES*WIDX_W-1:0] push_lane_word;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_push_word
        assign push_lane_word[gl*WIDX_W +: WIDX_W] =
            fifo_entry.lane_addr[gl*WORD_W + 2 +: WIDX_W];
    end
    endgenerate

    smem_pkg::smem_route_verdict_t push_verdict;

    smem_route_detect u_detect (
        .active   (fifo_entry.active_mask),
        .lane_word(push_lane_word),
        .verdict  (push_verdict)
    );

    // The queued form: the entry's direction picks which of the detector's two
    // fast bits the drain will read.
    smem_pkg::smem_route_ctrl_t push_ctrl;
    always_comb begin
        push_ctrl.fast       = fifo_entry.is_load ? push_verdict.fast_load
                                                  : push_verdict.fast_store;
        push_ctrl.mode       = push_verdict.mode;
        push_ctrl.value      = push_verdict.value;
        push_ctrl.shared_row = push_verdict.shared_row;
        push_ctrl.shared_oob = push_verdict.shared_oob;
    end

    // =====================================================================
    // SIMT decoupling FIFO (spec §5.7's second AGU FIFO)
    // =====================================================================
    logic              fifo_pop;
    logic              fifo_head_valid_q;
    logic [FIFO_W-1:0] fifo_head_data_q;
    logic [FIFO_W-1:0] fifo_push_data;

    // UNUSEDSIGNAL waiver: fifo_reg's free-running push counter serves
    // producers that compute in-flight totals; this unit gates on size_q and
    // full_q alone.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(FIFO_D+1):0] fifo_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

    assign fifo_push_data = {push_ctrl, fifo_entry};

    fifo_reg #(
        .WIDTH(FIFO_W),
        .DEPTH(FIFO_D)
    ) u_simt_fifo (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (fifo_push),
        .push_data   (fifo_push_data),
        .head_valid_q(fifo_head_valid_q),
        .head_data_q (fifo_head_data_q),
        .full_q      (fifo_full_q),
        .size_q      (fifo_size_q),
        .pushes_q    (fifo_pushes_q),
        .pop         (fifo_pop),
        // The freeze exemption in one line: this unit has no tick enable, so
        // the queue it owns has none either.
        .stall       (1'b0)
    );

    // UNUSEDSIGNAL waiver: the low two bits of each lane address are the
    // sub-word offset spec §5.7 masks away — head_lane_word slices from bit 2.
    /* verilator lint_off UNUSEDSIGNAL */
    smem_pkg::smem_fifo_entry_t head_entry;
    /* verilator lint_on UNUSEDSIGNAL */
    smem_pkg::smem_route_ctrl_t head_ctrl;
    assign head_entry = fifo_head_data_q[ENTRY_W-1:0];
    assign head_ctrl  = fifo_head_data_q[FIFO_W-1 -: CTRL_W];

    // Lane word indices of the head entry: addr[31:2], the masking made
    // structural.
    logic [LANES*WIDX_W-1:0] head_lane_word;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_head_word
        assign head_lane_word[gl*WIDX_W +: WIDX_W] =
            head_entry.lane_addr[gl*WORD_W + 2 +: WIDX_W];
    end
    endgenerate

    // =====================================================================
    // Pop gate (spec §5.7's two ownership windows)
    // =====================================================================
    logic busy_q;
    logic pop_allowed;

    assign pop_allowed = head_entry.is_load ? !(strm_owned_q || strm_acquire)
                                            : !(eng_owned_q  || eng_acquire);
    assign fifo_pop    = fifo_head_valid_q && !busy_q && pop_allowed;

    // =====================================================================
    // Pending access (the single in-flight entry)
    // =====================================================================
    logic                       pend_is_load_q;
    logic [WARP_W-1:0]          pend_warp_q;
    logic [DEST_W-1:0]          pend_dest_q;
    logic [LANES*WIDX_W-1:0]    pend_word_q;
    logic [LANES*WORD_W-1:0]    pend_st_q;
    smem_pkg::smem_route_ctrl_t pend_ctrl_q;
    logic [LANES-1:0]           residual_q;

    // Per-lane range verdict of the pending entry, stable for the whole access.
    logic [LANES-1:0] lane_oob;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_lane_view
        assign lane_oob[gl] =
            (pend_word_q[gl*WIDX_W + WORD_IN_W +: WORD_OOB_W] != '0);
    end
    endgenerate

    // =====================================================================
    // Service step
    // =====================================================================
    // A service cycle runs whenever the residual is non-empty — that is exactly
    // the window t+1 .. t+n, so it needs no busy_q qualifier.
    logic service_active;
    logic fast;
    assign service_active = (residual_q != '0);
    assign fast           = pend_ctrl_q.fast;

    logic [LANES-1:0] drain_serve;
    logic [SEL_W-1:0] drain_bank;
    logic [ROW_W-1:0] drain_row;
    logic             drain_oob;
    logic [SEL_W-1:0] drain_winner;

    smem_serial_drain u_drain (
        .residual   (residual_q),
        .lane_word  (pend_word_q),
        .lane_oob   (lane_oob),
        .serve      (drain_serve),
        .leader_bank(drain_bank),
        .leader_row (drain_row),
        .leader_oob (drain_oob),
        .winner     (drain_winner)
    );

    // A fast access retires its whole residual in one cycle; a slow one retires
    // the elected word's lanes. The residual update and the last-step verdict
    // read this one mask.
    logic [LANES-1:0] serve;
    assign serve = fast ? residual_q : drain_serve;

    // ---- the slow path's DELIVERY stage -------------------------------------
    // The election cone — priority encode, leader-word select, 32 serve
    // compares, the winner sweep — must never reach the banks in its own
    // cycle: its outputs are registered here and the bank access runs one
    // cycle later, off flops. Elections still run back to back (the residual
    // update above is the only loop), so a slow access's occupancy is its
    // distinct-word count plus this one delivery cycle; the fast path never
    // runs an election and keeps its single service cycle. Everything the
    // delivery cycle needs is pre-shaped in the election cycle — the one-hot
    // bank decode and the winner ^ bank XOR value are computed here and
    // registered, so the delivery cone is registers -> write network -> banks,
    // the same shape as the fast store's.
    logic             dlv_valid_q;
    logic             dlv_last_q;
    logic [LANES-1:0] dlv_serve_q;
    logic [SEL_W-1:0] dlv_bank_q;
    logic [BANKS-1:0] dlv_bank_oh_q;
    logic [ROW_W-1:0] dlv_row_q;
    logic             dlv_oob_q;
    logic [SEL_W-1:0] dlv_wxor_q;

    // The elected bank, one-hot — computed in the election cycle.
    logic [BANKS-1:0] drain_bank_oh;
    always_comb begin
        drain_bank_oh             = '0;
        drain_bank_oh[drain_bank] = 1'b1;
    end

    // An election runs on every slow service cycle; the delivery stage is
    // valid the cycle after each one.
    logic elect_active;
    assign elect_active = service_active && !fast;

    // =====================================================================
    // Bank array and its two port muxes
    // =====================================================================
    logic [BANKS-1:0]        bank_rd_en;
    logic [ROW_W-1:0]        bank_rd_row;
    logic [BANKS*WORD_W-1:0] bank_rd_data_q;
    logic [BANKS-1:0]        bank_wr_en;
    logic [BANKS*ROW_W-1:0]  bank_wr_row;
    logic [BANKS*WORD_W-1:0] bank_wr_data;

    logic [ROW_W-1:0] strm_row;
    assign strm_row = strm_rd_addr[ROW_LSB +: ROW_W];

    // ---- read side ---------------------------------------------------------
    // One shared row and a set of enables: a fast load reads its one row on
    // every bank (the row-uniformity its fast verdict required) in its single
    // service cycle; a slow load reads the elected bank alone in the DELIVERY
    // cycle, off the registered election; an out-of-range word enables
    // nothing. The two issue windows cannot overlap — a fast access never
    // arms the delivery stage.
    logic             fast_load_issue;
    logic             slow_load_issue;
    logic [BANKS-1:0] simt_rd_en;
    logic [ROW_W-1:0] simt_rd_row;

    assign fast_load_issue = service_active && fast && pend_is_load_q;
    assign slow_load_issue = dlv_valid_q && pend_is_load_q;
    assign simt_rd_en =
        fast_load_issue ? {BANKS{!pend_ctrl_q.shared_oob}}
      : slow_load_issue ? (dlv_bank_oh_q & {BANKS{!dlv_oob_q}})
                        : '0;
    assign simt_rd_row  = fast ? pend_ctrl_q.shared_row : dlv_row_q;

    // 2:1 selects, not arbiters: the two sources of each port are exclusive by
    // protocol (see the header). A streamer read spans all banks at one row.
    assign bank_rd_en  = strm_rd_en ? {BANKS{1'b1}} : simt_rd_en;
    assign bank_rd_row = strm_rd_en ? strm_row      : simt_rd_row;

    // ---- the read network --------------------------------------------------
    // Live on capture cycles, one behind each service cycle. A fast load uses
    // the access's own controls, which deliver bank(l)'s word to lane l; a slow
    // load forces every stage, which broadcasts the elected bank's word to all
    // 32 lanes — the free merge that retires every same-word lane at once.
    logic [STAGES-1:0]       rnet_mode;
    logic [STAGES-1:0]       rnet_value;
    logic [BANKS*WORD_W-1:0] rnet_out;
    logic [SEL_W-1:0]        cap_bank_q;

    assign rnet_mode  = fast ? pend_ctrl_q.mode  : {STAGES{1'b1}};
    assign rnet_value = fast ? pend_ctrl_q.value : cap_bank_q;

    butterfly_net #(
        .WIDTH    (WORD_W),
        .STAGES   (STAGES),
        .MERGE    (1'b0),
        .VALID_BIT(0)
    ) u_read_net (
        .in_data   (bank_rd_data_q),
        .ctrl_mode (rnet_mode),
        .ctrl_value(rnet_value),
        .out_data  (rnet_out)
    );

    // ---- the write network -------------------------------------------------
    // Per-lane records: the lane's store word, the row it targets, and a valid
    // bit that is what drops an inactive, unserved or out-of-range lane. A
    // fast store uses the access's own controls (rows differ per lane and
    // each bank takes its record's row) in its single service cycle; a slow
    // store runs in the DELIVERY cycle, all-XOR with the registered value
    // winner ^ elected bank — the s = l ^ b routing that lands the winning
    // lane's record on the elected bank, off flops.
    logic                    fast_store_issue;
    logic                    slow_store_issue;
    logic [LANES*WREC_W-1:0] simt_wrec;
    logic [STAGES-1:0]       wnet_mode;
    logic [STAGES-1:0]       wnet_value;
    logic [LANES*WREC_W-1:0] wnet_in;
    logic [BANKS*WREC_W-1:0] wnet_out;
    logic                    eng_client;

    assign fast_store_issue = service_active && fast && !pend_is_load_q;
    assign slow_store_issue = dlv_valid_q && !pend_is_load_q;
    assign eng_client       = ENG_WRITE_CLIENT && eng_cl_en;

    generate
    for (gl = 0; gl < LANES; gl++) begin : g_wrec
        assign simt_wrec[gl*WREC_W + WREC_DATA +: WORD_W] =
            pend_st_q[gl*WORD_W +: WORD_W];
        assign simt_wrec[gl*WREC_W + WREC_ROW +: ROW_W] =
            pend_word_q[gl*WIDX_W + SEL_W +: ROW_W];
        assign simt_wrec[gl*WREC_W + WREC_VALID] =
            ((fast_store_issue && residual_q[gl]) ||
             (slow_store_issue && dlv_serve_q[gl])) && !lane_oob[gl];
    end
    endgenerate

    // The engine's 2:1 input mux (ENG_WRITE_CLIENT = 1). Exclusivity with a
    // draining SHST is the grant protocol's, so this is a select and not an
    // arbiter — the same argument as the bank port muxes.
    assign wnet_in    = eng_client ? eng_cl_rec : simt_wrec;
    assign wnet_mode  = eng_client ? eng_cl_mode
                                   : (fast ? pend_ctrl_q.mode : {STAGES{1'b0}});
    assign wnet_value = eng_client ? eng_cl_value
                                   : (fast ? pend_ctrl_q.value : dlv_wxor_q);

    butterfly_net #(
        .WIDTH    (WREC_W),
        .STAGES   (STAGES),
        .MERGE    (1'b1),
        .VALID_BIT(WREC_VALID)
    ) u_write_net (
        .in_data   (wnet_in),
        .ctrl_mode (wnet_mode),
        .ctrl_value(wnet_value),
        .out_data  (wnet_out)
    );

    // What the network delivered, per bank. The row and the data are the
    // record's; the enable is its valid bit, narrowed on the slow path to the
    // one elected bank (all-XOR routes every OTHER bank a record too, and those
    // must not write).
    logic [BANKS-1:0]        net_wr_en;
    logic [BANKS*ROW_W-1:0]  net_wr_row;
    logic [BANKS*WORD_W-1:0] net_wr_data;

    generate
    for (gb = 0; gb < BANKS; gb++) begin : g_net_wr
        assign net_wr_row[gb*ROW_W +: ROW_W] =
            wnet_out[gb*WREC_W + WREC_ROW +: ROW_W];
        assign net_wr_data[gb*WORD_W +: WORD_W] =
            wnet_out[gb*WREC_W + WREC_DATA +: WORD_W];
        assign net_wr_en[gb] =
            wnet_out[gb*WREC_W + WREC_VALID]
            && (eng_client || fast || (dlv_bank_oh_q[gb] && !dlv_oob_q));
    end
    endgenerate

    generate
    if (ENG_WRITE_CLIENT) begin : g_eng_client
        // Every bank write is a delivered record, engine and SIMT alike.
        assign bank_wr_en   = net_wr_en;
        assign bank_wr_row  = net_wr_row;
        assign bank_wr_data = net_wr_data;
    end else begin : g_eng_dedicated
        // The engine drives the bank write ports directly; the write network
        // stays SIMT-only. Its address names a bank-row group, so one row goes
        // to every bank it enables.
        logic [ROW_W-1:0] eng_row;
        assign eng_row      = eng_wr_addr[ROW_LSB +: ROW_W];
        assign bank_wr_en   = eng_wr_en ? eng_wr_mask      : net_wr_en;
        assign bank_wr_row  = eng_wr_en ? {BANKS{eng_row}} : net_wr_row;
        assign bank_wr_data = eng_wr_en ? eng_wr_data      : net_wr_data;
    end
    endgenerate

    smem_bank_array u_banks (
        .clk      (clk),
        .rd_en    (bank_rd_en),
        .rd_row   (bank_rd_row),
        .rd_data_q(bank_rd_data_q),
        .wr_en    (bank_wr_en),
        .wr_row   (bank_wr_row),
        .wr_data  (bank_wr_data)
    );

    // The frozen 1-cycle streamer contract: the bank array's registered output
    // IS the port, with nothing in between.
    assign strm_rd_data_q = bank_rd_data_q;

    // =====================================================================
    // Capture stage — one cycle behind each service cycle, and the access's
    // BRAM-latency cycle
    // =====================================================================
    logic             cap_valid_q;
    logic             cap_last_q;
    logic [LANES-1:0] cap_serve_q;

    // The whole access is done once the capture of the LAST service cycle
    // lands.
    logic drain_done;
    assign drain_done = cap_valid_q && cap_last_q;

    // A SHLD to x0 completes the access and presents no writeback (the sim's
    // loads_dropped_x0 path); it frees the port exactly where a SHST does.
    logic wb_expected;
    assign wb_expected = pend_is_load_q && (pend_dest_q != '0);

    // =====================================================================
    // State
    // =====================================================================
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q        <= 1'b0;
            residual_q    <= '0;
            dlv_valid_q   <= 1'b0;
            dlv_last_q    <= 1'b0;
            dlv_serve_q   <= '0;
            dlv_bank_q    <= '0;
            dlv_bank_oh_q <= '0;
            dlv_row_q     <= '0;
            dlv_oob_q     <= 1'b0;
            dlv_wxor_q    <= '0;
            cap_valid_q   <= 1'b0;
            cap_last_q    <= 1'b0;
            cap_serve_q   <= '0;
            cap_bank_q    <= '0;
            wb_valid_q    <= 1'b0;
        end else begin
            // Occupancy. fifo_pop implies !busy_q, so the arms cannot race.
            if (fifo_pop) begin
                busy_q <= 1'b1;
            end else if (drain_done && !wb_expected) begin
                busy_q <= 1'b0;
            end else if (wb_valid_q && wb_take) begin
                busy_q <= 1'b0;
            end

            // Residual mask: seeded from the active mask, one service cycle's
            // worth retired per cycle.
            if (fifo_pop) begin
                residual_q <= head_entry.active_mask;
            end else if (service_active) begin
                residual_q <= residual_q & ~serve;
            end

            // Delivery stage: the registered election, applied to the banks
            // one cycle after it ran. The one-hot decode and the winner XOR
            // are pre-shaped here so the delivery cone starts at flops.
            dlv_valid_q <= elect_active;
            if (elect_active) begin
                dlv_last_q    <= ((residual_q & ~serve) == '0);
                dlv_serve_q   <= serve;
                dlv_bank_q    <= drain_bank;
                dlv_bank_oh_q <= drain_bank_oh;
                dlv_row_q     <= drain_row;
                dlv_oob_q     <= drain_oob;
                dlv_wxor_q    <= drain_winner ^ drain_bank;
            end

            // Capture stage — one cycle behind each bank access. A fast
            // access feeds it straight from its service cycle; a slow access
            // from its delivery cycle. cap_bank_q carries the elected bank
            // forward, because the read network's broadcast runs a cycle
            // after the read it steers.
            cap_valid_q <= (service_active && fast) || dlv_valid_q;
            if (service_active && fast) begin
                cap_last_q  <= 1'b1;
                cap_serve_q <= residual_q;
                cap_bank_q  <= '0;
            end else if (dlv_valid_q) begin
                cap_last_q  <= dlv_last_q;
                cap_serve_q <= dlv_serve_q;
                cap_bank_q  <= dlv_bank_q;
            end

            // Writeback buffer valid. drain_done cannot coincide with a take of
            // the same access's result — the take is strictly later.
            if (drain_done && wb_expected) begin
                wb_valid_q <= 1'b1;
            end else if (wb_valid_q && wb_take) begin
                wb_valid_q <= 1'b0;
            end
        end
    end

    // no-reset: the pending entry is consumed only under busy_q / residual_q /
    // cap_valid_q, all of which reset.
    always_ff @(posedge clk) begin
        if (fifo_pop) begin
            pend_is_load_q <= head_entry.is_load;
            pend_warp_q    <= head_entry.warp;
            pend_dest_q    <= head_entry.dest;
            pend_word_q    <= head_lane_word;
            pend_st_q      <= head_entry.st_data;
            pend_ctrl_q    <= head_ctrl;
        end
    end

    // Result gather. Each captured step writes only the lanes it retired, so
    // the 32 slots fill across the access and are complete at the last capture.
    // An out-of-range lane's bank was never read; its slot is forced to zero
    // (spec §5.7's out-of-range read returns 0).
    //
    // The pop clears all 32 slots so an INACTIVE lane (§2.6) reads zero rather
    // than the previous access's value: inactive lanes never enter the residual
    // and are therefore never captured, and zero is what the functional model
    // puts in their result slots. A pop cannot clobber a held result — it
    // requires !busy_q, and a held result keeps busy_q set.
    //
    // no-reset: res_data_q leaves the unit as wb_data_q, qualified by
    // wb_valid_q (reset).
    logic [LANES*WORD_W-1:0] res_data_q;
    always_ff @(posedge clk) begin
        if (fifo_pop) begin
            res_data_q <= '0;
        end else if (cap_valid_q && pend_is_load_q) begin
            for (int i = 0; i < LANES; i++) begin
                if (cap_serve_q[i]) begin
                    res_data_q[i*WORD_W +: WORD_W] <=
                        lane_oob[i] ? '0 : rnet_out[i*WORD_W +: WORD_W];
                end
            end
        end
    end

    // =====================================================================
    // Committed-state outputs
    // =====================================================================
    // These three carry the _q classification because they are what the sim's
    // current_*() accessors are: zero-logic functions of committed registers,
    // stable for the whole cycle, with no combinational path from any input.
    // Registering them would insert a cycle the sim does not have.
    assign strm_port_busy_q       = busy_q &&  pend_is_load_q;
    assign eng_wr_port_busy_q     = busy_q && !pend_is_load_q;
    assign store_path_quiescent_q = !fifo_head_valid_q &&
                                    !(busy_q && !pend_is_load_q);

    assign wb_warp_q = pend_warp_q;
    assign wb_dest_q = pend_dest_q;
    assign wb_data_q = res_data_q;

endmodule
