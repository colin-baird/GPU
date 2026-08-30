// tensor_seq — the tensor orchestrator's stream sequencer (spec §4.6.1). It
// owns two things and nothing else: WHEN each queued op starts, and the
// operand beat runs that feed the systolic array once one has.
//
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp) —
//   compute_pipeline_earliest() -> the two order countdowns below
//   compute_completion()        -> the descriptor's completion offsets
//   the schedule-commit block    -> tmma_go / move_go and scheduled_.push
//
// It holds no storage: two beat counters, two order countdowns, a descriptor
// register and a TENSOR_RD_LEAD-deep take pipe. Its area is flops and muxes,
// and its one timing question — the index leg into tensor_stage's read port —
// is a cross-module path, so it is measured at the cluster fit rather than by
// a probe of its own. That leg now terminates in tensor_stage's INDEX CAPTURE
// flops rather than in its select decode, which is what the third read-out
// stage bought and what this unit pays for with one more cycle of lead.
//
// ---------------------------------------------------------------------
// THE SCHEDULE
//
// Ops start in arrival order; the sequencer chooses the START CYCLE S of the
// op at tensor_stage's admitted head. S is the later of two independent
// bounds, exactly as the timing model computes it:
//
//   (a) PIPELINE ORDER — a pure function of the PREVIOUS started op:
//         TMMA after TMMA          S >= prev_S + DIM
//                                  (weight streams abut into the double
//                                  buffer; bubble-free back-to-back tiles)
//         TMEMLD/TMEMZ after TMMA  S >= prev_C
//         anything after a move    S >= prev_C
//       where prev_C is the previous op's CHAIN POINT (§4.6.1): a TMMA's
//       completion, and for a move the cycle after its last SMEM cycle —
//       S + 1 for a TMEMZ, S + BURST for a TMEMLD, which is one cycle ahead
//       of that move's own completion in both cases. The move rules are
//       §4.6.1's strict ordering, with the "execute may land ON the prior
//       completion cycle" identity for a TMMA predecessor.
//
//   (b) THE START GATE — a TMMA's weight run may only BEGIN once both of its
//       operands are resident in the staging buffer (never a mid-run stall;
//       a fixed-cadence array has no backpressure path). TMEMLD/TMEMZ read
//       no staging slot and are unbound by it.
//
// Both bounds are known ahead of time, which is what lets the sequencer lead
// them by the read-out depth. (a) is two saturating countdowns loaded at each
// start commit — cad_cnt_q counts to prev_S + DIM, comp_cnt_q counts to
// prev_C — and (b) is tensor_stage's str_ready_next3, which is its residency
// flag TENSOR_RD_LEAD cycles early.
//
// The SCHEDULE offsets are the other half and are pure constants of the class
// (tensor_pkg): a TMMA's completion — which is also its chain point — is
// C = S + TENSOR_TMMA_LAT (55 at the defaults); a move's CHAIN POINT is
// C = S + TENSOR_MOVE_LAT for a TMEMZ and C = S + BURST for a TMEMLD, whose
// SMEM window is its whole burst, and the op itself retires one cycle later
// still, when the drain presents the overwrite write (§4.6.1's move box).
//
// WHY A MOVE BETWEEN TWO TMMAS COSTS A BUBBLE. Nothing here special-cases it;
// it falls out of which countdown gates which candidate. Back-to-back TMMAs
// chain on cad_cnt_q, whose reference is the previous WEIGHT START, so the
// second tile completes DIM cycles after the first. Interpose a TMEMLD: it
// is a move, so it chains on comp_cnt_q and starts at the first TMMA's C; the
// TMMA behind it chains on the START GATE instead, because its fill may not
// overlap the TMEMLD's burst. That fill is decided at C + BURST at the
// earliest — the cycle after the burst's last read — its first read lands at
// C + BURST + 1, and its lookahead asserts from read index
// LEAD_IDX = max(FILL_READS - TENSOR_RD_LEAD, 0) — so the second TMMA starts
// at C + BURST + 1 + LEAD_IDX + TENSOR_RD_LEAD and completes TENSOR_TMMA_LAT
// later instead of at C + DIM: a gap of
// BURST + 1 + LEAD_IDX + TENSOR_RD_LEAD + TENSOR_TMMA_LAT - DIM
// = 2 + 1 + 5 + 3 + 55 - 16 = 50 cycles at the defaults. (The BURST and
// LEAD_IDX terms are what track a geometry change; folding them into a literal
// only reads as general at one geometry.)
//
// The gap grows one-for-one with each term it chains on, because the two arms
// chain on different references (cadence vs. completion). The third read-out
// stage costs nothing here — its lookahead clamp only binds on a fill shorter
// than TENSOR_RD_LEAD, and every fill is FILL_READS = 8 reads. The timing
// model computes the same 50 and pins it in the interleave test in
// sim/tests/test_tensor_orchestrator.cpp; this arm shifts with the terms it
// chains on, which is the property that test exists to hold.
//
// ---------------------------------------------------------------------
// COMMIT LEAD FOLLOWS PHYSICAL BINDING
//
// A start is COMMITTED at or before S. How far before is decided by ONE
// question — what does this op physically bind on its take cycle? — not by
// its op class, which is why the three classes differ:
//
//   TMMA   — binds the staging buffer's read ports: weight beat 0 must be ON
//            the array at S and the read-out is TENSOR_RD_LEAD deep, so beat
//            0's index is driven at S - TENSOR_RD_LEAD. Commit is there.
//   TMEMZ  — binds NOTHING. Its take moves no data, claims no slot and
//            touches no scratchpad port; tensor_stage's take path for it is a
//            queue pop and nothing else. So it takes the same lead a TMMA
//            does, clamped by how early it becomes the admitted head:
//            commit = max(head-visible, S - TENSOR_RD_LEAD).
//   TMEMLD — binds the scratchpad read port: the first read of its
//            full-bandwidth burst IS presented on the take cycle, under the
//            committed grant, and the streamer walks the remaining beats from
//            there. It therefore commits AT its S and cannot lead at all.
//
// `str_take` fires on the commit cycle for both moves and at S for a TMMA,
// where tensor_stage loads its slot stream countdown; the TMMA's take is the
// commit delayed by TENSOR_RD_LEAD, held in tmma_take_sr_q.
//
// The head does not advance until the take, so tmma_pend blocks a second
// commit of the same op during a TMMA's lead. The order countdowns already
// exclude it at the shipped geometry (a TMMA reloads cad_cnt_q to
// DIM + TENSOR_RD_LEAD - 1, far above the lead); tmma_pend makes "one commit
// per op" hold for any DIM rather than as arithmetic luck. A move needs no
// such guard: its take is its commit.
//
// RESIDUAL LEAD. A TMEMZ's commit leads its S by r = comp_cnt_q read on the
// commit cycle, which the gate bounds to TENSOR_RD_LEAD. r is the whole lead
// when the op has been waiting at the head (the ordinary case — a TMEMZ needs
// no fill, so tensor_stage admits it as soon as the previous fill retires,
// tens of cycles before the completion it chains on) and clamps to 0 when the
// op only just became the head, which is the tightest schedule the
// architecture produces: a TMEMZ accepted at A reaches the head at A+1,
// commits there with r = 0, drives its row write at A+2 and has it presented
// at A+3. S is max(order bound,
// head-visible) either way — the clamp delays the commit, never the start.
//
// Since the admitted head advances the cycle AFTER a take, an op's commit can
// never precede its predecessor's take by less than one cycle. With the leads
// above that is slack for every schedule the architecture produces, save one
// residue: a TMEMZ that itself commits with r < TENSOR_RD_LEAD passes
// TENSOR_RD_LEAD - r cycles of it on to a TMMA behind it whose operands are
// already resident.
//
// ---------------------------------------------------------------------
// THE START-CURSOR GAP
//
// The commit lead above has a consequence outside this unit. tensor_stage's
// admitted head advances on str_take, so for a TMEMZ it advances at the
// COMMIT, up to TENSOR_RD_LEAD cycles before that op's execute cycle S. For
// the rest of that window tensor_stage's "next op" view already shows the op
// BEHIND the TMEMZ — while the schedule says nothing has started yet.
//
// That is a real divergence wherever tensor_stage keys a decision on "what
// starts next", because the timing model keys the same decision on its START
// cursor — the index `scheduled_.current_size()` into the command queue, which
// names the next op BY START ORDER. The one such decision is the SMEM request
// condition's TMEMLD term (compute_needs_smem_request()): composed without
// this wire, a TMEMLD queued behind a blocked TMEMZ has its grant requested —
// and therefore acquired — early, and since a TMEMLD's own start gate is the
// committed grant, it then STARTS early. `start_gap` closes exactly that
// window.
//
//   start_gap is HIGH on [take, S] and LOW from S + 1.
//
// THE UPPER END IS INCLUSIVE, and that is the whole subtlety. The model's
// start cursor is a COMMITTED count: an op is pushed onto scheduled_ during
// its start cycle S and the count only reports it from S + 1. So on cycle S
// the model still names the STARTING op as "next", not the one behind it —
// the take cursor and the start cursor re-converge at S + 1, not at S.
//
// Per class:
//   TMMA   — takes at S (its commit is led, but its TAKE is the pipe's output,
//            which lands on S), so its window is the single cycle {S}. Not
//            redundant: on that cycle tensor_stage's admit queue can go empty
//            and its head-bypass can present the op BEHIND the TMMA, which
//            without this term would raise a request the model does not.
//   TMEMZ   — takes at its led commit S - r, so its window is r + 1 cycles.
//            The take-cycle term reads `str_queued`, not `str_valid`: a
//            TMEMZ presented through tensor_stage's head-bypass (admitted
//            into an empty queue and taken on the same cycle) is NOT
//            reported, and needs no report — on that cycle the op at the
//            stage's arrival head IS the bypassed TMEMZ, so the TMEMLD
//            request clause this gap qualifies is false already. Keying the
//            term on the queued flop keeps the request condition off the
//            stage's live admit cone, which is what its consumer (the
//            scratchpad's combinational acquire wire) needs.
//   TMEMLD — DELIBERATELY ABSENT. It commits only at comp_cnt_q == 0, so it
//            takes at its own S; and on that cycle the model's cursor still
//            names the TMEMLD itself, so the request must stay ASSERTED. That
//            is the cycle its burst drives the scratchpad port under the
//            grant — suppressing it would release ownership on the burst
//            cycle. Excluding it is load-bearing, not an omission.
//
// ---------------------------------------------------------------------
// THE BEAT RUNS, AND THE INDEX/DATA TABLE
//
// tensor_array's boundary contract: weight beats are runs of exactly DIM
// consecutive valid cycles carrying B's rows 0..DIM-1 in order; the paired
// activation run is exactly DIM cycles starting exactly 1 cycle after the
// weight run's first beat; consecutive tiles' runs abut and never overlap.
//
// tensor_stage's read-out contract: an index driven at cycle X is captured at
// X, selected at X+1, muxed at X+2, and its 128-bit logical tile row is on the
// port during X + TENSOR_RD_LEAD. So, writing S for the start cycle:
//
//   port  beat        index cycle     stage MUX cycle   data = array beat
//   ----  ----------  --------------  ----------------  -----------------
//   W     r = 0..15   S + r - 3       S + r - 1         S + r
//   A     i = 0..15   S + i - 2       S + i             S + i + 1
//
//   W index run  [S-3, S+DIM-4]   W beats  [S,   S+DIM-1]
//   A index run  [S-2, S+DIM-3]   A beats  [S+1, S+DIM  ]
//
// The MUX and beat columns are pinned to S and do not move with the read-out
// depth; only the index column does, which is what keeps the array's boundary
// contract and every residency margin in tensor_stage untouched by a deeper
// read-out.
//
// Both index runs are exactly DIM cycles and the A run is the W run delayed
// by one, so the array's "+1" rule is satisfied by construction rather than
// by comparison. For back-to-back tiles the next commit is at S+DIM-3, one
// cycle after this run's last W index — the two runs abut on both ports with
// no overlap and no gap, which is the 16-cycle cadence.
//
// The index legs are COUNTER-DIRECT: w_rd_row/a_rd_row are the beat counters
// straight out (they idle at 0, which is beat 0's value, so the run's first
// index needs no mux), and the slot legs are one 2:1 mux at most. This is
// deliberate — the sequencer-to-select path is the one cross-module
// combinational edge in the cluster and it is only measured at the cluster
// fit, so it is kept to a counter and a mux by design, not by accident.
//
// The array-facing streams are tensor_stage's read-port outputs wired
// straight through. That is not a shortcut: this unit is the only driver of
// those read ports and drives them for beat cycles alone, so w_rd_valid_q is
// the TENSOR_RD_LEAD-delayed echo of the run counters — the beat valid
// itself, already aligned to the data it qualifies and frozen by the same
// wire. A second valid pipeline here would be a duplicate that could only
// ever disagree.
//
// ---------------------------------------------------------------------
// THE DESCRIPTOR HANDOFF (the drain tracker pins against this)
//
// One REGISTERED descriptor per started op, in start order, at most one per
// cycle — both by construction, since at most one op commits per cycle and
// desc_valid_q pulses during the DESCRIPTOR CYCLE P = commit + 1. By the
// commit rules above that is
//
//     TMMA          P = S - 2            (so C = P + 2 + TENSOR_TMMA_LAT)
//     TMEMLD        P = S + 1            (so C = P + BURST - 1)
//     TMEMZ         P = S - r + 1        (so C = P + r), r the residual lead
//
// A TMMA's P is commit + 1 and its commit leads S by TENSOR_RD_LEAD, so P
// tracks the read-out depth: deepening the read-out moves P earlier relative
// to S and the drain side's fixed offsets off P grow to match, which is what
// keeps every TMEM event on its absolute cycle.
//
// and the payload {desc_op_q, desc_warp_q, desc_row_q, desc_hi_q} is the
// started op's class, issuing warp, issue-resolved effective row and TMMA
// half. Everything else the drain side needs is a fixed offset from P and a
// package constant: for a TMMA the array exits output row i at
// P + 3 + i + TENSOR_ARRAY_LAT (which is also that row's accumulate-read
// cycle, and the row it reads is desc_row_q + i), and its accumulated write
// is presented TMEM_RMW_PIPE cycles later. No numeric timing field is
// published, because publishing one would put the same arithmetic in two
// places.
//
// desc_done_q is the one piece of the schedule the drain tracker cannot
// generate: a move's C is a couple of cycles at most after its start, and a
// TMEMLD's start is only decided ON its start cycle, so no downstream register
// can be set in time. desc_done_q is that register — a REGISTERED pulse
// asserted during a move's CHAIN POINT C, for both move classes, which is the
// cycle the drain drives the overwrite port (the write presents, and the op
// retires, one cycle later). A TMMA's completion is the drain tracker's, which
// sees its descriptor
// TENSOR_TMMA_LAT + 1 cycles ahead of it. The two never coincide: a move
// after a TMMA starts at the TMMA's C, and a TMMA after a move completes
// TENSOR_TMMA_LAT cycles after the move's, so the head_done_q the drain
// tracker forms from them still carries at most one completion per cycle,
// in arrival order.
//
// desc_done_q is a WIRE OF ITS OWN, not a flag on the descriptor pulse. A
// TMEMZ's descriptor rides its commit and its completion rides its S, and
// the residual lead separates the two by r cycles. Tying them together would
// mean holding the descriptor back to C, and a TMEMZ that commits with r = 1
// completes on the very cycle the op behind it — a TMMA that became the head
// one cycle after the TMEMZ's take — publishes its own descriptor at S-2.
// That is two descriptors in one cycle, and the one-per-cycle stream is what
// makes the drain tracker's ordering trivial. Publishing at the commit and
// arming completion separately keeps both properties with one extra flop.
//
// No buffering is needed on this path. At most one op is committed per cycle
// and the descriptor is consumed as a stream, so a single payload register
// carries it; a queue would only move the drain tracker's own buffering
// upstream of the boundary.
//
// ---------------------------------------------------------------------
// FREEZE. `stall` is the REGISTERED backward global writeback-stall freeze
// — the arbiter's registered stall, high on the frozen cycle itself
// (spec §4.7). Every register is enabled by tick_en = !stall and every
// outgoing pulse — str_take, the read enables, the descriptor valid — is
// gated by it. The whole schedule is logical time: the countdowns, the beat
// counters and the take pipe all hold together, so a frozen cycle
// re-evaluates identically and the run resumes mid-beat exactly where it
// paused. This is the only pause there is; once a run starts it completes
// unconditionally, because the array has no backpressure path and the freeze
// is global.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_seq #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2,
    // and must match the tensor_stage instance this unit indexes.
    parameter int unsigned SLOTS = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Systolic array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM   = tensor_pkg::TENSOR_ARRAY_DIM
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Admitted-op view in (REGISTERED forward, show-ahead: tensor_stage's
    // oldest admitted, not-yet-started op). str_ready_next3 is the start gate
    // TENSOR_RD_LEAD cycles early — the lead the read-out depth obliges.
    // UNUSEDSIGNAL waiver: str_cmd is the whole command record, of which the
    // sequencer reads the class and the drain descriptor's fields; the
    // operand bases are tensor_stage's business and are carried past this
    // unit unread.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic                                    str_valid,
    input  tensor_pkg::tensor_cmd_t                 str_cmd,
    /* verilator lint_on UNUSEDSIGNAL */
    // The admitted-op view's QUEUED half (REGISTERED forward: tensor_stage's
    // admit-queue head-valid flop): str_valid without its same-cycle
    // head-bypass term. Read by `start_gap`'s TMEMZ clause alone, so that
    // the SMEM request condition it qualifies is a function of committed
    // state — see the per-class derivation in the header.
    input  logic                                    str_queued,
    input  logic [$clog2(SLOTS)-1:0]                str_w_slot,
    input  logic [$clog2(SLOTS)-1:0]                str_a_slot,
    input  logic                                    str_ready_next3,

    // Scratchpad ownership status in (REGISTERED forward: tensor_stage's
    // committed read-port grant). A TMEMLD's burst is presented on its take
    // cycle with no ownership check of its own, so the take is gated here.
    input  logic                                    smem_owned_q,

    // Staging-buffer read-out data in (REGISTERED forward, TENSOR_RD_LEAD
    // cycles after the index): the 128-bit logical tile rows.
    input  logic                                    w_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_rd_data_q,
    input  logic                                    a_rd_valid_q,
    input  logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Staging-buffer read-out index out (COMBINATIONAL forward: the
    // synchronous-RAM read-port shape tensor_stage's header pins, which
    // captures these into its INDEX CAPTURE registers at the end of this
    // cycle — the leg is a port hop into a flop, not a path into a decode).
    output logic                                    w_rd_en,
    output logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    output logic [$clog2(DIM)-1:0]                  w_rd_row,
    output logic                                    a_rd_en,
    output logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    output logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Array-facing operand streams out (REGISTERED forward: tensor_stage's
    // read-port flops, wired through). Runs of exactly DIM consecutive beats,
    // the activation run starting one cycle after its paired weight run.
    output logic                                    w_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_row_data_q,
    output logic                                    a_row_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_row_data_q,

    // Descriptor stream out (REGISTERED forward: one pulse per started op,
    // in start order, at most one per cycle — see the header for the pulse
    // cycle P and the offsets that hang off it). desc_done_q says this
    // descriptor's op completes on this very cycle, which only a move ever
    // does.
    output logic                                    desc_valid_q,
    output tensor_pkg::tensor_op_e                  desc_op_q,
    output logic [tensor_pkg::TENSOR_WARP_W-1:0]    desc_warp_q,
    output logic [tensor_pkg::TMEM_ROW_W-1:0]       desc_row_q,
    output logic                                    desc_hi_q,
    output logic                                    desc_done_q,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // tensor_stage's admit queue). Asserted on the op's COMMIT cycle, which
    // is class-dependent (COMMIT LEAD FOLLOWS PHYSICAL BINDING above): a
    // TMMA's and a TMEMLD's take is its start cycle S, but a TMEMZ's take is
    // its commit at max(head-visible, S - TENSOR_RD_LEAD) — up to RD_LEAD
    // cycles BEFORE its execute cycle.
    output logic                                    str_take,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // tensor_stage's SMEM request condition). High while an op this unit has
    // already TAKEN has not yet reached its start cycle — the width of the
    // commit lead, which only a TMEMZ ever has (see THE START-CURSOR GAP).
    // It is the wire that lets tensor_stage key its "TMEMLD next to start"
    // request on the START cursor rather than on its admit head.
    output logic                                    start_gap,

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in this unit).
    input  logic                                    stall
);

    localparam int SLOT_W  = $clog2(SLOTS);
    localparam int ROW_W   = $clog2(DIM);
    localparam int RD_LEAD = tensor_pkg::TENSOR_RD_LEAD;
    localparam int L_TMMA  = tensor_pkg::TENSOR_TMMA_LAT;

    // A TMEMLD's SMEM window is its whole burst, so its chain point sits
    // LD_LAG cycles past a TMEMZ's: C = S + BURST against S + TENSOR_MOVE_LAT.
    // Every TMEMLD-specific term below is that one constant.
    localparam int BURST   = tensor_pkg::TENSOR_TMEMLD_BURST;
    localparam int LD_LAG  = BURST - tensor_pkg::TENSOR_MOVE_LAT;

    // Both countdowns are loaded on a TMMA commit at cycle X, from which
    // S = X + RD_LEAD, and they are read from X + 1 onward. The cadence bound
    // S + DIM is then DIM + RD_LEAD - 1 cycles away and the completion bound
    // S + L_TMMA is L_TMMA + RD_LEAD - 1 — the load values, and the widths that
    // must hold them.
    localparam int CAD_LOAD_I  = DIM + RD_LEAD - 1;
    localparam int COMP_LOAD_I = L_TMMA + RD_LEAD - 1;
    localparam int CAD_W  = $clog2(CAD_LOAD_I + 1);
    localparam int COMP_W = $clog2(COMP_LOAD_I + 1);

    // Sized constants are formed through an int localparam and a part-select:
    // a bare `(DIM - 1)` is a 32-bit expression and truncating it silently is
    // exactly the width sloppiness the lint gate exists to catch.
    localparam int ROW_LAST_I  = DIM - 1;

    localparam logic [CAD_W-1:0]  CAD_ONE   = {{(CAD_W-1){1'b0}}, 1'b1};
    localparam logic [CAD_W-1:0]  CAD_LOAD  = CAD_LOAD_I[CAD_W-1:0];
    localparam logic [CAD_W-1:0]  CAD_LEAD  = RD_LEAD[CAD_W-1:0];
    localparam logic [COMP_W-1:0] COMP_ONE  = {{(COMP_W-1){1'b0}}, 1'b1};
    localparam logic [COMP_W-1:0] COMP_LOAD = COMP_LOAD_I[COMP_W-1:0];
    localparam logic [COMP_W-1:0] COMP_LEAD = RD_LEAD[COMP_W-1:0];
    localparam logic [COMP_W-1:0] COMP_LDLAG = LD_LAG[COMP_W-1:0];
    localparam logic [ROW_W-1:0]  ROW_ONE   = {{(ROW_W-1){1'b0}}, 1'b1};
    localparam logic [ROW_W-1:0]  ROW_LAST  = ROW_LAST_I[ROW_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- order countdowns (compute_pipeline_earliest) ----------------------
    // cad_cnt_q: cycles from now to prev_S + DIM, saturating at 0. Meaningful
    // only while prev_tmma_q.
    // comp_cnt_q: cycles from now to the previous started op's completion,
    // saturating at 0. Both read 0 from reset, which is the empty-schedule
    // case: the first op is bound by its start gate alone.
    logic                prev_tmma_q;
    logic [CAD_W-1:0]    cad_cnt_q;
    logic [COMP_W-1:0]   comp_cnt_q;

    // ---- take pipe ---------------------------------------------------------
    // A TMMA's take is its commit delayed by the read-out lead: RD_LEAD shift
    // stages, so the take lands on S however deep the read-out is. Any stage
    // still holding the commit means the op has been committed and not yet
    // taken, which is what blocks a second commit of it.
    logic [RD_LEAD-1:0] tmma_take_sr_q;

    logic tmma_take;
    logic tmma_pend;
    assign tmma_take = tmma_take_sr_q[RD_LEAD-1];
    assign tmma_pend = |tmma_take_sr_q;

    // ---- start decision ----------------------------------------------------
    logic cand_tmma;
    logic cand_tmemz;
    logic cand_tmemld;
    assign cand_tmma   = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMMA);
    assign cand_tmemz  = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ);
    assign cand_tmemld = str_valid && (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // Order bounds, read on the COMMIT cycle and therefore slackened by that
    // op's lead: a TMMA and a TMEMZ may commit up to RD_LEAD cycles before
    // their bound, a TMEMLD only at it.
    logic tmma_order_ok;
    assign tmma_order_ok = prev_tmma_q ? (cad_cnt_q  <= CAD_LEAD)
                                       : (comp_cnt_q <= COMP_LEAD);

    // The TMEMZ commit bound, the one predicate both the move gate and the
    // start gap read (the gap keys it on the QUEUED view, the gate on the
    // presented one — see the header's per-class derivation).
    logic tmemz_lead_ok;
    assign tmemz_lead_ok = (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMZ)
                        && (comp_cnt_q <= COMP_LEAD);

    logic tmma_go;
    logic move_go;
    assign tmma_go = cand_tmma && str_ready_next3 && tmma_order_ok
                  && !tmma_pend;
    assign move_go = cand_tmemz  ? tmemz_lead_ok
                   : cand_tmemld ? ((comp_cnt_q == '0) && smem_owned_q)
                                 : 1'b0;

    logic tmma_commit;
    logic move_commit;
    assign tmma_commit = tmma_go && tick_en;
    assign move_commit = move_go && tick_en;

    // A move's take IS its commit; a TMMA's is the pipe's output.
    assign str_take = tick_en && (move_go || tmma_take);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            prev_tmma_q <= 1'b0;
            cad_cnt_q   <= '0;
            comp_cnt_q  <= '0;
        end else if (tick_en) begin
            if (tmma_commit) begin
                // S = now + RD_LEAD, so from next cycle the cadence bound is
                // DIM + RD_LEAD - 1 cycles away and the completion bound
                // L_TMMA + RD_LEAD - 1.
                prev_tmma_q <= 1'b1;
                cad_cnt_q   <= CAD_LOAD;
                comp_cnt_q  <= COMP_LOAD;
            end else if (move_commit) begin
                // S = now + r, where r is this cycle's comp_cnt_q, and the new
                // bound is this move's CHAIN POINT: S + TENSOR_MOVE_LAT for a
                // TMEMZ — one cycle past the old bound, so the countdown simply
                // HOLDS and then resumes its ordinary decrement — and
                // LD_LAG cycles beyond that for a TMEMLD, whose SMEM window is
                // its whole burst. A TMEMLD commits only at r = 0, so the sum
                // below is exactly LD_LAG for it and cannot overflow.
                prev_tmma_q <= 1'b0;
                cad_cnt_q   <= '0;
                if (cand_tmemld) begin
                    comp_cnt_q <= comp_cnt_q + COMP_LDLAG;
                end
            end else begin
                if (cad_cnt_q != '0) begin
                    cad_cnt_q <= cad_cnt_q - CAD_ONE;
                end
                if (comp_cnt_q != '0) begin
                    comp_cnt_q <= comp_cnt_q - COMP_ONE;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tmma_take_sr_q <= '0;
        end else if (tick_en) begin
            tmma_take_sr_q <= {tmma_take_sr_q[RD_LEAD-2:0], tmma_commit};
        end
    end

    // ---- beat runs ---------------------------------------------------------
    // The weight run's index cycles are [commit, commit + DIM - 1] and the
    // activation run's are that window delayed by one. Each counter idles at
    // 0 — DIM is a power of two and ROW_W is its log, so the counter wraps
    // from ROW_LAST back to 0 as the run ends — which is why the run's first
    // index needs no mux on the row leg.
    logic              w_run_q;
    logic [ROW_W-1:0]  w_beat_q;
    logic [SLOT_W-1:0] w_slot_q;

    logic              a_start_q;
    logic              a_run_q;
    logic [ROW_W-1:0]  a_beat_q;
    logic [SLOT_W-1:0] a_slot_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_run_q   <= 1'b0;
            w_beat_q  <= '0;
            a_start_q <= 1'b0;
            a_run_q   <= 1'b0;
            a_beat_q  <= '0;
        end else if (tick_en) begin
            a_start_q <= tmma_commit;

            if (tmma_commit) begin
                w_run_q  <= 1'b1;
                w_beat_q <= ROW_ONE;
            end else if (w_run_q) begin
                w_beat_q <= w_beat_q + ROW_ONE;
                if (w_beat_q == ROW_LAST) begin
                    w_run_q <= 1'b0;
                end
            end

            if (a_start_q) begin
                a_run_q  <= 1'b1;
                a_beat_q <= ROW_ONE;
            end else if (a_run_q) begin
                a_beat_q <= a_beat_q + ROW_ONE;
                if (a_beat_q == ROW_LAST) begin
                    a_run_q <= 1'b0;
                end
            end
        end
    end

    // no-reset: w_slot_q / a_slot_q are only consumed while their run is in
    // progress (w_run_q / a_run_q, both reset), and the commit that starts a
    // run loads them in the same cycle. The weight run's first index falls on
    // the commit cycle itself, before the load, so that one beat takes the
    // slot straight off the admitted head.
    always_ff @(posedge clk) begin
        if (tick_en && tmma_commit) begin
            w_slot_q <= str_w_slot;
            a_slot_q <= str_a_slot;
        end
    end

    assign w_rd_en   = tick_en && (tmma_commit || w_run_q);
    assign w_rd_slot = tmma_commit ? str_w_slot : w_slot_q;
    assign w_rd_row  = w_beat_q;

    assign a_rd_en   = tick_en && (a_start_q || a_run_q);
    assign a_rd_slot = a_slot_q;
    assign a_rd_row  = a_beat_q;

    // The read ports are driven for beat cycles alone, so their registered
    // returns are the array beats — valid and data from the same flop stage,
    // frozen by the same wire.
    assign w_row_valid_q = w_rd_valid_q;
    assign w_row_data_q  = w_rd_data_q;
    assign a_row_valid_q = a_rd_valid_q;
    assign a_row_data_q  = a_rd_data_q;

    // ---- descriptor handoff ------------------------------------------------
    logic desc_push;
    assign desc_push = tmma_commit || move_commit;

    // Chain-point arming for the move classes. A TMEMZ committed at X with
    // residual lead r reaches its chain point at X + r + 1, so its ARM cycle —
    // the cycle whose edge sets desc_done_q — is X + r. r = 0 arms
    // combinationally off the commit; r >= 1 rides a shift register RD_LEAD
    // deep, entered at bit r-1 so it reaches bit 0 exactly r cycles later.
    // Overlapping moves are safe: two arms would mean two equal chain points,
    // and the schedule is strictly ordered.
    //
    // Only a TMEMZ can inject here: the injection compares against a NON-ZERO
    // comp_cnt_q, and a TMEMLD commits only at zero.
    logic [RD_LEAD-1:0] done_pipe_q;
    logic [RD_LEAD-1:0] done_inject;

    genvar gk;
    generate
    for (gk = 1; gk <= RD_LEAD; gk++) begin : g_done_inject
        localparam int                K  = gk;
        localparam logic [COMP_W-1:0] KV = K[COMP_W-1:0];
        assign done_inject[gk-1] = move_commit && (comp_cnt_q == KV);
    end
    endgenerate

    // A TMEMLD arms LD_LAG cycles later than a TMEMZ would, because its chain
    // point waits on the LAST beat of its burst. That delay rides a chain of
    // its OWN rather than done_pipe_q, which is also the start-cursor gap
    // (below) and must stay clear of the burst window — a gap asserted there
    // would suppress the streamer's request mid-burst.
    logic ld_commit;
    logic ld_arm;
    assign ld_commit = move_commit && cand_tmemld;

    generate
    if (LD_LAG > 0) begin : g_ld_lag
        logic [LD_LAG-1:0] ld_lag_q;
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                ld_lag_q <= '0;
            end else if (tick_en) begin
                ld_lag_q[0] <= ld_commit;
                for (int unsigned i = 1; i < LD_LAG; i++) begin
                    ld_lag_q[i] <= ld_lag_q[i-1];
                end
            end
        end
        assign ld_arm = ld_lag_q[LD_LAG-1];
    end else begin : g_ld_now
        // A single-read burst reaches its chain point the cycle after the take,
        // exactly as a TMEMZ with r = 0 does.
        assign ld_arm = ld_commit;
    end
    endgenerate

    logic done_arm;
    assign done_arm = (move_commit && !cand_tmemld && (comp_cnt_q == '0))
                   || done_pipe_q[0]
                   || ld_arm;

    // ---- the start-cursor gap ---------------------------------------------
    // done_pipe_q is already the residual-lead countdown, so the gap needs no
    // state of its own — see THE START-CURSOR GAP in the header for what it
    // means and why tensor_stage needs it.
    //
    // The window is [take, S] INCLUSIVE of the start cycle, because the model's
    // start cursor is a COMMITTED one: it pushes the started op during S and
    // the count the request condition indexes with only sees it at S + 1.
    //
    // Per class:
    //   TMMA   — takes at S, so the window is the single cycle {S}, which is
    //            tmma_take (the take pipe's output) exactly.
    //   TMEMZ  — takes at its led commit X = S - r. A TMEMZ commits with
    //            done_pipe_q[r-1] loaded at the end of X and the bit walks down
    //            to position 0 by X + r = S, so `|done_pipe_q` covers
    //            [X+1, S] and the commit term covers X itself.
    //   TMEMLD — DELIBERATELY EXCLUDED. It commits only at comp_cnt_q == 0, so
    //            it takes at its own S and injects nothing into done_pipe_q;
    //            its burst lag rides ld_lag_q, which this term does not read.
    //            Excluding it is not an optimization: on a TMEMLD's own S the
    //            model's next-by-start-cursor pointer still names the TMEMLD
    //            ITSELF, so the request must stay ASSERTED there — that is the
    //            cycle the burst drives the port under the grant. Suppressing
    //            it would release ownership on the burst cycle.
    //
    // FREEZE. This is a LEVEL, not an action, so it carries NO tick_en term —
    // the same treatment tensor_stage gives its own smem_req level, and for the
    // same reason. Its inputs (str_valid / str_cmd from tensor_stage's flops,
    // comp_cnt_q, done_pipe_q, tmma_take_sr_q) all hold through a freeze, so the
    // gap holds with them and the request condition it qualifies stays the pure
    // function of committed state that both units' freeze contracts promise.
    // Gating it with tick_en would drop it on frozen cycles and let the
    // suppressed request reappear mid-freeze — harmless in state, since the
    // grant register and smem_acquire are both tick_en-gated, but a real-time
    // disagreement with the timing model, which recomputes this condition on
    // every evaluate.
    assign start_gap = tmma_take
                    || (str_queued && tmemz_lead_ok)
                    || (|done_pipe_q);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            done_pipe_q  <= '0;
            desc_valid_q <= 1'b0;
            desc_done_q  <= 1'b0;
        end else if (tick_en) begin
            done_pipe_q  <= (done_pipe_q >> 1) | done_inject;
            desc_valid_q <= desc_push;
            desc_done_q  <= done_arm;
        end
    end

    // no-reset: the payload is only consumed while desc_valid_q (reset) is
    // set, and the commit that raises it loads the payload in the same cycle.
    always_ff @(posedge clk) begin
        if (tick_en && desc_push) begin
            desc_op_q   <= str_cmd.op;
            desc_warp_q <= str_cmd.warp;
            desc_row_q  <= str_cmd.effective_row;
            desc_hi_q   <= str_cmd.tmma_hi;
        end
    end

endmodule
