// tensor_stage — the tensor orchestrator's operand staging buffer and SMEM
// streamer (spec §4.6.1, §5.7). It owns the tile-pair slots, the fill
// scheduler and its address generator, the SMEM read-port ownership request,
// the A-operand reuse compare, the TMEMLD burst bypass, the start gate, and
// the array-facing read-out, with the §2.2 intra-tile XOR row swizzle undone
// on the fill write path so the buffer is logical-indexed.
//
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp). Field for field —
//   compute_stage_fill_startable()  -> fill_startable
//   compute_stage_fetch_cycles()    -> fill_last_idx + 1 (FETCH_PER_TILE per
//                                      tile; the A phase skipped on reuse)
//   compute_tile_fetches()          -> FETCH_PER_TILE (fixed by the operand
//                                      rule; see "Fixed-length fill" below)
//   fill_read_at()                  -> fill_addr, the per-cycle bank-row read
//   compute_stage_slots_in_use()    -> slots_in_use / slot_busy_q
//   compute_needs_smem_request()    -> needs_smem / smem_req
//   FillEntry::ready_cycle          -> slot_ready_q
//   buffered_a_                     -> a_res_valid_q / a_res_base_q
//   tensor_tile_row_addr() (isa.h)  -> xbar_chunk, the fill-write crossbar
//
// The mirror is exact in structure and offset by one cycle in the fill: the
// model presents a fill's first read on the cycle it admits the op, this unit
// on the cycle after (THE FILL DECISION IS PIPELINED, below). Every fill read
// and everything downstream of one — ready_cycle, the lookahead, a
// residency-bound tile start — therefore sits +1 against the model; admission
// itself does not move.
//
// ---------------------------------------------------------------------
// STORAGE: a flop array, not block RAM (rule 2 is satisfied trivially — no
// RAM, no ROM, no wide multiply, so no rtl/prim/ wrapper is instantiated).
//
// The geometry decides it. A fill read is a WHOLE aligned bank row: 32 banks x
// 32 b = 1,024 bits landing in one cycle (spec §4.6.1's full-bandwidth fetch),
// and the fill schedule is pinned with no drain slack — the read cannot be
// spread over extra cycles. An M10K in simple-dual-port mode tops out at a x40
// port, so a 1,024-bit write would need ~26 blocks ganged purely for width, on
// a structure holding 8 Kb total; the read side would then need a second such
// gang to serve 128-bit rows. MLABs were rejected as well: they would mean a
// new rtl/prim/ wrapper (four artifacts, its own fit assertion) for 1 KB of
// storage. So the buffer is ~8 Kb of fabric registers — SLOTS x 2 tiles x
// 256 B — CE-gated by the freeze discipline and read out through muxes. The
// cost lands in ALMs and the read mux is the timing question the fit probe
// (rtl/synth/probes/tensor_stage/) exists to answer; the verdict and the
// rejected alternatives are recorded in resources/fpga_resource_budget.md so
// they are not re-litigated.
//
// ---------------------------------------------------------------------
// THE FILL DECISION IS PIPELINED: DECIDE AT k, ACT AT k+1
//
// Deciding that a fill starts — is there an op at the arrival head, is the
// previous fill retired, is a slot free, is a TMEMLD burst still owed, is the
// read-port grant committed, does the activation tile hit the reuse compare,
// which slot does it land in — is a wide cone rooted in tensor_cmd_fe's head
// flops. ACTING on that decision drives the scratchpad address port and loads
// the read-out select. Both in one cycle does
// not fit 6.667 ns under cluster placement: the decision cone plus the
// sequencer's candidate mux into the SELECT flops was the dominant violating
// family of the cluster fit. So the two are split by a flop.
//
//   cycle k    (DECIDE)  admit the op — seq_take, the admit-queue push, the
//                        TMEMLD block, the slot claim, the round-robin
//                        advance, the A-residency capture, and the whole fill
//                        descriptor (slots, reuse flag, both bases) — and set
//                        fill_go_q. No scratchpad read.
//   cycle k+1  (ACT)     the fill's FIRST read. Its address comes from the
//                        registered descriptor alone (a first read is always
//                        the weight tile's low bank row), and so does the
//                        read-out select decode. Nothing in this cycle reaches
//                        back into the admission cone.
//   cycle k+2..          the run cycles, off fill_active_q / fill_cnt_q as
//                        before.
//
// ADMISSION TIMING IS UNCHANGED by the split, which is what keeps the whole
// upstream boundary still. The engine accepts a new decision on the cycle the
// fill in progress presents its LAST read — one cycle earlier in the fill's own
// life than the old "no fill active" test, which lands the next decision on
// exactly the cycle it landed on before. Back-to-back fills therefore keep
// their one-cycle read spacing and every fill read simply moves +1.
//
// WHAT DOES MOVE, uniformly and by exactly one cycle: every fill read, hence
// slot_ready_q, hence str_ready_next3, hence a residency-bound tile start.
// Order-bound starts — the
// steady-state DIM-cycle TMMA cadence — do not move, because nothing about
// admission or take timing moved.
//
// ---------------------------------------------------------------------
// FIXED-LENGTH FILL, PINNED READ ORDER
//
// The operand rule (spec §4.6.1 C1) pins every TMMA operand base and every
// TMEMLD burst base to a bank-row multiple, so a 256 B tile is ALWAYS exactly
// FETCH_PER_TILE = 2 aligned bank-row reads — the whole point of keeping C1 is
// that the fill length never varies and the address generator is a fixed-count
// walk. A fill therefore presents exactly one aligned bank-row read per cycle,
// on consecutive cycles from the cycle after its decision, in the pinned order:
//
//   phase B — the weight tile's bank rows, ascending from
//             floor(b_base / ROW_BYTES) * ROW_BYTES
//   phase A — the activation tile's bank rows, ascending, same rule
//
// On an A-reuse hit the A phase is skipped ENTIRELY: a reuse fill *is* the B
// phase alone and ends when B's last row retires. The read presented on fill
// cycle k is thus fully determined by k, the two bases and the reuse flag —
// exactly what fill_read_at() computes in the timing model.
//
// ---------------------------------------------------------------------
// THE SMEM READ PIPELINE, AND WHY THE READ-OUT MARGINS HOLD
//
// The timing model moves no bytes and charges a fill read as consumed by the
// slot on the cycle its address is presented; RTL cannot. The alignment here
// is the physically true one, and it is the same one the spec already implies
// for TMEMLD: a burst's SMEM read cycle is X and its TMEM row write is
// presented at X+1 (spec §4.6.1) — i.e. one cycle of registered RAM read.
//
//   cycle k    : smem_rd_addr / smem_rd_en presented (combinational out of
//                registered fill state — the ordinary RAM address-port shape;
//                the banks register it at the end of k)
//   cycle k+1  : smem_rd_data_q presents that bank row; this unit captures it
//                at the end of k+1
//   cycle k+2  : the bank row is readable out of the flop array
//
// slot_ready_q — the start gate — asserts the cycle after the fill's last read,
// which the decide/act split places at DECIDE + fetch_cycles + 1. The array
// consumes rows in the SAME order the fill fetched them and at 1 row/cycle,
// while a fill delivers CH_PER_FILL = 8 rows per cycle, so consumption can
// never overtake the fill.
//
// THE RESIDENCY / READ-OUT WINDOW TABLE. The cycle that matters for a row is
// its MUX cycle, because that is when the buffer is sampled — and the MUX
// cycle is pinned to the array beat, not to the index, so it is a fixed offset
// from the tile's start S whatever the read-out depth is (weight beat r muxes
// at S+r-1, activation beat i at S+i; see the read-out section below).
//
// Writing F for the DECIDE cycle, group g of the fill (g = 0 is B's low bank
// row) is read at F+g+1, is on smem_rd_data_q ALONE during F+g+2, and is in the
// flop array from F+g+3. The earliest start S is what the lookahead permits:
// str_ready_next3 first asserts on the fill read whose index is
// fill_last_idx - (TENSOR_RD_LEAD - 1), clamped at 0, and S is TENSOR_RD_LEAD
// cycles after that.
//
//   cold fill (n = 4; lookahead from F+2, so S = F+5)
//     B lo  bus F+2  flops F+3  first mux S-1  = F+4   flops (margin 1)
//     B hi  bus F+3  flops F+4  first mux S+7  = F+12  flops
//     A lo  bus F+4  flops F+5  first mux S    = F+5   flops (margin 0, exact)
//     A hi  bus F+5  flops F+6  first mux S+8  = F+13  flops
//   reuse fill (n = 2; lookahead from F+1, so S = F+4)
//     B lo  bus F+2  flops F+3  first mux S-1  = F+3   flops (margin 0, exact)
//     B hi  bus F+3  flops F+4  first mux S+7  = F+11  flops
//     (A is resident from the previous fill)
//
// EVERY WINDOW IS A FLOP READ, so THERE IS NO READ-DURING-WRITE BYPASS. The
// buffer is the only source the read-out muxes; the SMEM return bus is not
// wired into it.
//
// The reason is the read-out depth, and the two families show it from opposite
// sides. A MUX cycle is pinned to the array beat, so making the read-out deeper
// moves the INDEX earlier and leaves the MUX where it was; the lookahead that
// must cover the extra depth, though, cannot reach back past the fill's first
// read, so a reuse fill's start is pushed one cycle LATER instead. The fill
// walk stays put while the beats that read it move away from it — in the full
// fill by holding still (A lo, margin 0) and in the reuse fill by sliding one
// cycle out of the bus-only cycle it used to land on (B lo, margin 0). At
// read-out depth 2 that reuse B-lo beat WAS the bypass, and it was the only
// window that ever reached it.
//
// Two margins being exactly 0 is why this is not left as a comment: the
// arithmetic above is re-derived from the elaborated parameters and enforced by
// an elaboration-time guard (see the read-out window guard, below), which fails
// the build rather than silently reading a stale flop if any of FETCH_PER_TILE,
// CH_PER_FILL, the fill walk or TENSOR_RD_LEAD ever moves a beat back onto the
// bus-only cycle. Restoring forwarding is then a deliberate act with a
// diagnostic pointing at it, not an omission discovered in silicon.
//
// ---------------------------------------------------------------------
// THE READ-OUT IS THREE STAGES, AND THE INDEX PORT REGISTERS ON ARRIVAL
//
// w_rd_* / a_rd_* are addresses in, w_rd_data_q / a_rd_data_q are the 128-bit
// tile rows out TENSOR_RD_LEAD = 3 CYCLES LATER — a synchronous RAM read port
// with two registered address stages, the prim_ram_sdp shape at two more
// cycles of depth.
//
//   cycle X   (CAPTURE) the port's own registers: enable, slot and logical row
//                       captured exactly as presented. Nothing else reads the
//                       port wires, so the cross-module leg out of tensor_seq
//                       terminates in a flop and both ends of the SELECT cone
//                       are registers.
//   cycle X+1 (SELECT)  5:32 one-hot decode over {slot, logical row} — no key,
//                       no XOR, no forwarding compare, nothing but the two
//                       captured registers.
//                       Registered into {w,a}_rd_sel_q.
//   cycle X+2 (MUX)     one-hot AND-OR over the buffer flops.
//                       Registered into {w,a}_rd_data_q.
//   cycle X+3           the row is on the port.
//
// WHY THREE AND NOT TWO. The two-stage form took its address combinationally,
// so the real path was tensor_seq's beat counters and candidate mux, across
// the module boundary, into the select decode, and it
// was the whole violating family of the cluster fit — every one of them ending
// in this stage's select flops. The remedy under the tree's pipelining policy is
// a register on the leg, and a register on the leg is only legal if the
// sequencer can lead by one more cycle, which is what depth 3 buys. The port
// still takes its address the way a synchronous RAM does — combinational in,
// registered inside — because that is prim_ram_sdp's own ren/raddr shape; what
// changed is that the registering now happens BEFORE the decode instead of
// after it.
//
// THE CONTRACT FOR THE STREAM SEQUENCER, which pins against this boundary:
//
//   to present array beat B at cycle C, drive the read index at C-3.
//
// So the weight run for a tile starting at S needs w_rd_row = 0 at S-3, THREE
// cycles before the array sees beat 0, and the first activation index at S-2.
// str_ready_next3 exists for exactly that: it is str_ready three cycles early,
// and it is the signal the sequencer's start decision leads on. The
// pipeline-earliest term the sequencer ANDs with it is a countdown it already
// knows arbitrarily far ahead, so the lookahead is complete.
//
// THE LOOKAHEAD BOTTOMS OUT AT THE FILL'S FIRST READ, and that bound — not the
// read-out depth — is what fixes a reuse fill's start. A fill of n reads is
// resident at F+n+1, so a lookahead of TENSOR_RD_LEAD wants to assert at
// F+n+1-TENSOR_RD_LEAD, i.e. from read index n-TENSOR_RD_LEAD. For a REUSE
// fill (n = 2) that index is negative: the cycle it names is the DECIDE cycle
// F, and asserting there would carry the admission cone into the sequencer's
// start decision and back into the SELECT flops — the exact path the decide/act
// split exists to cut. So the index clamps at 0, the lookahead asserts from the
// fill's first read F+1, and a reuse-bound tile starts at F+4 rather than the
// F+3 its residency alone would allow. That one cycle is the cost of the
// registered index leg and it falls only on a start that is BOTH residency-
// bound and behind its own reuse fill; order-bound starts — the steady-state
// DIM-cycle cadence — are untouched, because the sequencer's countdowns lead by
// the same amount they are read early by.
//
// The two read ports are specialized — the W port reads weight tiles only and
// the A port activation tiles only — because that is all the sequencer needs
// (a weight beat and an activation beat are consumed in the same cycle) and it
// halves each one-hot from SLOTS*2*DIM to SLOTS*DIM.
//
//
// ---------------------------------------------------------------------
// §2.2 NORMALIZATION HAPPENS ON THE FILL WRITE, NOT THE READ
//
// The buffer stores tile rows in LOGICAL order. The §2.2 un-permutation
//
//     chunk(r) = (r & 8) | ((r & 7) ^ T),   T = (base >> 8) & 7
//
// — isa.h's tensor_tile_row_addr(), the single authority — is applied to the
// landing bank row on its way into the flops, so the read side is a plain
// row-indexed lookup with no key anywhere in it.
//
// THE ENABLING FACT is that the permutation preserves bit 3. One physical bank
// row carries CH_PER_FILL contiguous physical chunks; because bit 3 survives,
// those are exactly one ALIGNED GROUP of CH_PER_FILL logical rows, permuted
// among themselves and never spilling into the other group. Normalization is
// therefore a key-controlled permutation strictly WITHIN the landing row: one
// XOR-indexed crossbar between the registered SMEM return and the buffer
// flops. No cross-row movement, no second write port, and the fill's address
// walk is untouched — it still walks physical bank rows in the pinned order.
//
// WHY IT LIVES HERE. Read-side normalization would put a key-controlled XOR
// ahead of the select decode, and the key it needs belongs to the fill that is
// still landing: the key register is written at the end of the fill's first
// read cycle, so a beat whose SELECT falls that early has to source it from
// seq_cmd_q instead — a same-cycle path out of tensor_cmd_fe's head flops,
// through the admission cone, into the select flops. That is the shape of path
// the cluster fit failed on. On the write side the key travels in
// fill_wr_key_x_q, a REGISTER by the data-return cycle, so the whole cone
// leaves the read path — and, since the read-during-write bypass is gone, the
// key has no read-side consumer at all.
//
// THE KEY'S FANOUT IS ISOLATED BY REPLICATION. The 3-bit key selects all
// CH_PER_FILL of the 128-bit chunk muxes at once — ~1,024 LUT select inputs off
// one register, which the fitter will not duplicate on its own and which was
// the cluster fit's second violating family. So the capture block writes one
// physical copy per crossbar output chunk, held apart by a Quartus
// DONT_MERGE_REGISTER attribute. Same value everywhere; only the loading is
// split. No copy is kept for the read side, which reads no key at all.
//
// ---------------------------------------------------------------------
// SLOTS, AND WHY THE ACTIVATION STORE IS ALLOCATED SEPARATELY
//
// Capacity accounting is the spec's: SLOTS tile-PAIR slots, one claimed on the
// cycle its fill is decided and held until its operand stream ends (S + DIM),
// and a fill for a TMMA may not be decided while all of them are held. That
// count — slot_busy_q,
// allocated round-robin on the weight (pair) pointer — is compute_stage_slots_
// in_use() exactly.
//
// Inside the array the activation store is allocated on its OWN round-robin
// pointer, which advances only on a fill that actually fetches A (never on a
// reuse hit). This is what makes an A-reuse hit cost the B phase alone with no
// data movement: the reusing op simply reads the activation store the previous
// fill wrote. The alternative — copying 2 Kb from one slot to the next — would
// need a second 1,024-bit write source on every activation half.
//
// It is safe without any extra interlock, which the pair-slot rule already
// buys. Number the fills that fetch A (the "cold" fills) in order. Activation
// store `a` written by cold fill C1 is next written by C2, the SLOTS-th cold
// fill after it. Its readers are C1 and every reuse op up to (not including)
// the next cold fill C1', so its last reader is the TMMA immediately before
// C1'. Counting in TMMAs, index(C2) >= index(C1') + SLOTS - 1, hence
// index(C2) - SLOTS >= index(C1') - 1 = index(last reader); and the pair-slot
// rule says C2's fill cannot start until TMMA index(C2) - SLOTS has finished
// streaming. C2 therefore writes strictly after the last reader's last read.
//
// ---------------------------------------------------------------------
// THE ADMIT VIEW (upstream tensor_cmd_fe, downstream stream sequencer)
//
// This unit is the consumer of tensor_cmd_fe's arrival-queue view: it reads
// seq_valid_q / seq_cmd_q and drives seq_take. It ADMITS ops strictly in
// arrival order, and admitting is what the timing model calls pushing an entry
// onto filled_ — the prefix of the command queue whose operands the streamer
// has taken responsibility for. TAKEN-WHEN, per op class:
//
//   TMMA    — admitted on the cycle its fill is DECIDED, one cycle before that
//             fill's first read (which requires the SMEM read-port grant to be
//             committed already, spec §5.7).
//   TMEMLD  — admitted as soon as it is startable; it needs no fill and no
//             slot, but it does need the read port later, for its single
//             full-bandwidth burst, so admitting it BLOCKS every subsequent
//             fill until that burst cycle has passed (the non-overlap rule).
//   TMEMZ   — admitted as soon as it is startable; no fill, no slot, no SMEM,
//             and it blocks nothing behind it.
//
// Admitted ops are held in a small in-order queue and presented to the stream
// sequencer as str_* — the oldest admitted, not-yet-started op, with its slots
// and its start-gate status. The queue is an rtl/common/fifo_reg with ONE
// addition: a head bypass, so an op admitted into an empty queue is presented
// the SAME cycle rather than the next. That is not cosmetic. A TMEMZ accepted
// at cycle A reaches the arrival head at A+1, is admitted at A+1, and its
// single TMEM write is presented at A+2 — the tightest schedule the
// architecture produces (and the one tensor_cmd_fe's header pins) — so admit
// and start must be able to land on the same cycle. Both bypass sources are
// flop outputs; the mux is a first-word-fall-through admission path, not
// combinational forward data.
//
// ADMIT_DEPTH sizing. The timing model's filled_ prefix is unbounded, so a
// queue that is too shallow would delay a fill the model runs early. It cannot
// change any start cycle once ADMIT_DEPTH >= 2*FETCH_PER_TILE + 2: when the
// queue is full and its head starts at T, the op admitted in its place decides
// its fill at T+1, reads from T+2 and is resident at T+2+2*FETCH_PER_TILE,
// while the ADMIT_DEPTH-1 ops still ahead of it occupy that many distinct start
// cycles, so it cannot start before T+ADMIT_DEPTH anyway. The default 8 carries
// margin over the required 6.
//
// tensor_cmd_fe's INFLIGHT_DEPTH bounds taken-but-not-completed ops and must
// therefore be at least ADMIT_DEPTH plus the started-but-not-completed
// population (floor(TENSOR_TMMA_LAT/DIM) + 1 = 4 TMMAs at the default
// cadence — starts in the half-open window [S, S+TENSOR_TMMA_LAT) at DIM
// spacing): 12 at these
// defaults. inflight_full_q is honored as an admit gate regardless, because
// seq_take while full is an interface violation — but a correctly sized
// cluster never reaches it, and reaching it WOULD perturb fill timing.
//
// ---------------------------------------------------------------------
// SMEM SIDE (row 21a shape; stub-facing)
//
// The ownership handshake is timing_discipline.md row 21(a) verbatim: a
// REGISTERED grant (smem_owned_q) asserted only once the committed
// read-port-busy status (smem_port_busy_q) is clear, plus one COMBINATIONAL
// backward acquire wire (smem_acquire) that closes the one-cycle acquisition
// race in the streamer's favor. smem_req is the request level itself —
// compute_needs_smem_request(): a TMEMLD burst that is next to start (through
// and including its burst cycle), a fill staged or in progress, or a fill that
// could be decided this cycle but for the grant. The grant is held for the few
// cycles of a fill or a burst and released between; the FILL window, not the
// tile period, is the ownership window.
//
// The three clauses tile the whole decide-through-last-read window with no
// hole, which is what makes the grant safe to read under: the decide cycle is
// covered by the startable clause (it is the very condition that admitted the
// op), the staged cycle and every run cycle by the fill-in-progress clause. The
// release therefore lands the cycle after the last read, never inside a fill.
//
// THE START CURSOR, AND WHY THE TMEMLD TERM IS QUALIFIED. "Next to start" is
// the model's START cursor — the index scheduled_.current_size() into the
// command queue. This unit's admitted head is NOT that cursor: it advances on
// str_take, and the sequencer takes a TMEMZ at its COMMIT, up to
// TENSOR_RD_LEAD cycles before that op's execute cycle (tensor_seq's COMMIT
// LEAD FOLLOWS PHYSICAL BINDING). For the width of that lead the head already
// shows the op BEHIND the TMEMZ while the schedule has started nothing.
//
// Left unqualified, that is a real composition defect rather than a cosmetic
// one: a TMEMLD queued behind a blocked TMEMZ would have its grant requested
// and ACQUIRED early, and because a TMEMLD's own start gate is the committed
// grant (`smem_owned_q`), it would then START early — the machine running
// ahead of the timing model. `start_gap` is the sequencer's report of exactly
// that window, and ANDing its complement into clause (a) makes the term key on
// the start cursor, which is what the model does.
//
// The window runs THROUGH the starting op's own start cycle, because the
// model's cursor is a committed count that only reports a start from S + 1.
// A TMEMLD is deliberately not in it: on a TMEMLD's own start cycle the
// model's cursor still names that TMEMLD, so the request must stay asserted —
// that is the cycle its burst drives the port under the grant. tensor_seq's
// header carries the per-class derivation.
//
// The counterpart here is a testbench memory model, not a SharedMemoryUnit:
// the full §5.7 contract (SHLD/SHST drain interaction, the single-port
// fallback ordering) is an explicit non-goal at this rung and belongs to the
// future SMEM cluster. What this unit pins is the shape.
//
// FILL/BURST ARBITRATION. There is none, and none is needed: the two are
// structurally exclusive. A TMEMLD is admitted only once the fill in progress
// is presenting its LAST read, and once admitted it blocks every fill until its
// burst has been taken, so the only cycle a fill read and a burst could share
// is the admit cycle itself — and a TMEMLD's burst rides its START, which the
// sequencer orders behind the completion of the very TMMA whose fill that read
// belongs to (spec §4.6.1's strict move ordering, tens of cycles later). So
// smem_rd_en is driven by at most one of them on any cycle. The
// burst's returned bank row is not consumed here — burst_data_valid_q
// qualifies smem_rd_data_q for the cluster to route to TMEM, one cycle after
// the burst cycle. The drain tracker drives tensor_mem's depth-1 ovw port on
// that same cycle, so the row write is PRESENTED one cycle later still — the
// move write-present runs one cycle behind the timing model's, a documented
// physical-constraint divergence (see tensor_drain.sv's header): the model
// moves no data, so it never met the return-register cycle.
//
// ---------------------------------------------------------------------
// FREEZE. `stall` is the COMBINATIONAL backward global writeback-stall freeze
// (spec §4.7). Every register is enabled by tick_en = !stall, and every
// outgoing pulse — seq_take, smem_rd_en, smem_acquire — is gated by it, so a
// frozen cycle admits nothing, fetches nothing, and neither acquires nor
// releases ownership; it re-evaluates identically once the stall clears. The
// request LEVEL smem_req is a pure function of committed state and is
// unaffected by the freeze, matching the model, where the request condition is
// recomputed on every evaluate while only the grant register is gated.
//
// The one thing the freeze relies on the scratchpad side for: a fill read
// whose data cycle lands under a stall keeps its capture pending
// (fill_wr_valid_q holds) and writes on the first unfrozen cycle, so
// smem_rd_data_q must hold across the freeze too. It does, because the
// writeback-stall freeze is global — the banks are frozen by the same wire.
//
// GEOMETRY. DIM = 16 is fixed in v1 (the sim's config validates it), and the
// §2.2 swizzle is defined on a 4-bit row index with a 3-bit key: the fill
// crossbar's expression k ^ T over CH_PER_FILL chunks is written for that
// shape. BANKS and SLOTS
// generalize; DIM does not, and a different DIM needs the swizzle re-derived
// from spec §2.2 first.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module tensor_stage #(
    // Tile-pair slots: spec §4.6.1's tensor_stage_pair_slots. Must be >= 2.
    parameter int unsigned SLOTS       = tensor_pkg::TENSOR_STAGE_PAIR_SLOTS,
    // Systolic array dimension: spec §4.6.1's tensor_array_dim.
    parameter int unsigned DIM         = tensor_pkg::TENSOR_ARRAY_DIM,
    // Scratchpad banks: spec §5.7's shared_mem_banks.
    parameter int unsigned BANKS       = tensor_pkg::SMEM_BANKS,
    // Admitted-but-not-started capacity (see the header's sizing note).
    parameter int unsigned ADMIT_DEPTH = 8,
    // A-operand reuse: spec §4.6.1's tensor_stage_a_reuse. 0 disables the
    // compare, so every fill fetches both tiles.
    parameter int unsigned A_REUSE     = 1
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Command view in (REGISTERED forward, show-ahead: tensor_cmd_fe's
    // arrival head — the oldest op not yet taken).
    input  logic                                    seq_valid_q,
    input  tensor_pkg::tensor_cmd_t                 seq_cmd_q,
    input  logic                                    inflight_full_q,

    // Admitted-op view out (show-ahead over registered sources: the admit
    // queue's head, or an op admitted into an empty queue this cycle). The
    // oldest admitted, not-yet-started op — the stream sequencer's start
    // candidate. str_ready is the start gate; str_ready_next3 is it THREE
    // cycles early, for the read-index lead the three-cycle read-out requires.
    output logic                                    str_valid,
    output tensor_pkg::tensor_cmd_t                 str_cmd,
    output logic [$clog2(SLOTS)-1:0]                str_w_slot,
    output logic [$clog2(SLOTS)-1:0]                str_a_slot,
    output logic                                    str_uses_slot,
    output logic                                    str_ready,
    output logic                                    str_ready_next3,

    // Array-facing read-out address in (COMBINATIONAL forward: the
    // synchronous-RAM read-port shape, prim_ram_sdp's ren/raddr — the port
    // captures them into its INDEX CAPTURE registers at the end of this cycle
    // and nothing else reads these wires. See the header's read-out section).
    input  logic                                    w_rd_en,
    input  logic [$clog2(SLOTS)-1:0]                w_rd_slot,
    input  logic [$clog2(DIM)-1:0]                  w_rd_row,
    input  logic                                    a_rd_en,
    input  logic [$clog2(SLOTS)-1:0]                a_rd_slot,
    input  logic [$clog2(DIM)-1:0]                  a_rd_row,

    // Array-facing read-out data out (REGISTERED forward, TENSOR_RD_LEAD-cycle
    // read latency): the 128-bit LOGICAL tile row, §2.2 row swizzle undone.
    output logic                                    w_rd_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] w_rd_data_q,
    output logic                                    a_rd_valid_q,
    output logic [DIM*tensor_pkg::TENSOR_ACT_W-1:0] a_rd_data_q,

    // Scratchpad read port out (address/enable combinational out of registered
    // fill state — the RAM address-port shape; the banks register them). One
    // aligned bank row per cycle, in the pinned fill order, or a TMEMLD's
    // single full-bandwidth burst.
    output logic                                    smem_rd_en,
    output logic [tensor_pkg::SMEM_ADDR_W-1:0]      smem_rd_addr,

    // Scratchpad read data in (REGISTERED forward: the addressed bank row, one
    // cycle after its address). burst_data_valid_q qualifies it as a TMEMLD
    // burst row for the cluster to route to TMEM; a fill row is consumed here.
    input  logic [BANKS*32-1:0]                     smem_rd_data_q,
    output logic                                    burst_data_valid_q,

    // Scratchpad ownership handshake (spec §5.7, timing_discipline.md row
    // 21(a)). smem_req is the request level; smem_owned_q is the REGISTERED
    // grant; smem_port_busy_q is the committed read-port-busy status read back
    // before acquiring.
    output logic                                    smem_req,
    output logic                                    smem_owned_q,
    input  logic                                    smem_port_busy_q,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // tensor_cmd_fe's arrival queue). Asserted on the cycle an op is admitted.
    output logic                                    seq_take,

    // Backward control out (COMBINATIONAL: producer = this unit, consumer =
    // the SharedMemoryUnit's load-pop gate). Asserted during the evaluate of
    // the cycle the grant is staged, resolving a same-cycle acquisition tie in
    // the streamer's favor.
    output logic                                    smem_acquire,

    // Backward control in (COMBINATIONAL: producer = the stream sequencer,
    // consumer = this unit). Illegal while !str_valid. For a TMEMLD, also
    // illegal without the committed grant (`smem_owned_q`): the burst drives
    // the scratchpad read port on the take cycle with no ownership check of
    // its own, so a graceless take would read outside the ownership window —
    // a spec 5.7 violation the sequencer must make structurally impossible
    // (SVA assumption a_tmemld_take_owns_port).
    input  logic                                    str_take,

    // Backward control in (COMBINATIONAL: producer = the stream sequencer,
    // consumer = this unit's SMEM request condition). High while an op the
    // sequencer has taken has not yet reached its start cycle — see the START
    // CURSOR note in the SMEM SIDE section below.
    input  logic                                    start_gap,

    // Backward control in (COMBINATIONAL: producer = the global
    // writeback-stall freeze, consumer = every register in this unit).
    input  logic                                    stall
);

    localparam int CMD_W       = tensor_pkg::TENSOR_CMD_W;
    localparam int ADDR_W      = tensor_pkg::SMEM_ADDR_W;
    localparam int ACT_W       = tensor_pkg::TENSOR_ACT_W;

    localparam int SLOTS_I     = SLOTS;
    localparam int DIM_I       = DIM;
    localparam int SLOT_W      = $clog2(SLOTS);
    localparam int ROW_W       = $clog2(DIM);
    localparam int CHUNK_W     = DIM * ACT_W;             // 128: one tile row
    localparam int ROW_BYTES   = BANKS * 4;               // 128
    localparam int ROW_SH      = $clog2(ROW_BYTES);       // 7
    localparam int ROWSEL_W    = ADDR_W - ROW_SH;         // 8
    localparam int CH_PER_FILL = ROW_BYTES / DIM;         // 8 tile rows/fetch
    localparam int SUB_W       = $clog2(CH_PER_FILL);     // 3
    localparam int FETCH_PER_TILE = (DIM * DIM) / ROW_BYTES;  // 2
    localparam int HALF_W      = $clog2(FETCH_PER_TILE);  // 1
    localparam int IDX_W       = HALF_W + 1;              // 2: fill read index
    localparam int SWZ_W       = 3;                       // §2.2 key width
    localparam int SWZ_SH      = 8;                       // T = (base >> 8) & 7
    localparam int CNT_W       = $clog2(SLOTS + 1);
    localparam int STRM_W      = $clog2(DIM);
    localparam int ENTRY_W     = CMD_W + 2 * SLOT_W + 1;

    // Sized constants are formed through an int localparam and a part-select:
    // a bare `(SLOTS - 1)` is a 32-bit expression and truncating it silently is
    // exactly the width sloppiness the lint gate exists to catch.
    localparam int SLOT_LAST_I = SLOTS - 1;
    localparam int IDX_LAST_R_I = FETCH_PER_TILE - 1;
    localparam int IDX_LAST_F_I = 2 * FETCH_PER_TILE - 1;
    localparam int STRM_LAST_I  = DIM - 1;

    // The lookahead index: the fill read from which the slot is resident within
    // RD_LEAD cycles. A fill of n reads is resident at DECIDE + n + 1 and its
    // read index k runs at DECIDE + 1 + k, so the condition is
    // k >= n - RD_LEAD = fill_last_idx - (RD_LEAD - 1). It CLAMPS AT 0 rather
    // than reaching further back: index -1 names the DECIDE cycle, and
    // asserting there would put the admission cone back inside the sequencer's
    // start decision (the header's THE LOOKAHEAD BOTTOMS OUT AT THE FILL'S
    // FIRST READ). The clamp also subsumes the degenerate single-read fill.
    localparam int RD_LEAD      = tensor_pkg::TENSOR_RD_LEAD;
    localparam int LEAD_BACK_I  = RD_LEAD - 1;
    localparam int LEAD_IDX_R_I = (IDX_LAST_R_I > LEAD_BACK_I)
                                ? (IDX_LAST_R_I - LEAD_BACK_I) : 0;
    localparam int LEAD_IDX_F_I = (IDX_LAST_F_I > LEAD_BACK_I)
                                ? (IDX_LAST_F_I - LEAD_BACK_I) : 0;

    localparam logic [SLOT_W-1:0] SLOT_ONE  = {{(SLOT_W-1){1'b0}}, 1'b1};
    localparam logic [SLOT_W-1:0] SLOT_LAST = SLOT_LAST_I[SLOT_W-1:0];
    localparam logic [CNT_W-1:0]  CNT_ONE   = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_SLOTS = SLOTS[CNT_W-1:0];
    localparam logic [IDX_W-1:0]  IDX_ONE   = {{(IDX_W-1){1'b0}}, 1'b1};
    localparam logic [IDX_W-1:0]  IDX_LAST_REUSE = IDX_LAST_R_I[IDX_W-1:0];
    localparam logic [IDX_W-1:0]  IDX_LAST_FULL  = IDX_LAST_F_I[IDX_W-1:0];
    localparam logic [IDX_W-1:0]  LEAD_IDX_REUSE = LEAD_IDX_R_I[IDX_W-1:0];
    localparam logic [IDX_W-1:0]  LEAD_IDX_FULL  = LEAD_IDX_F_I[IDX_W-1:0];
    localparam logic [STRM_W-1:0] STRM_ONE  = {{(STRM_W-1){1'b0}}, 1'b1};
    localparam logic [STRM_W-1:0] STRM_LAST = STRM_LAST_I[STRM_W-1:0];

    logic tick_en;
    assign tick_en = !stall;

    // ---- storage -----------------------------------------------------------
    // SLOTS x 2 tiles x DIM rows x CHUNK_W bits of fabric registers (8 Kb at
    // the defaults).
    // Indexed by LOGICAL tile row: the §2.2 swizzle is undone by the fill
    // write crossbar, so the read side needs no key.
    logic [CHUNK_W-1:0] wbuf_q [SLOTS][DIM];
    logic [CHUNK_W-1:0] abuf_q [SLOTS][DIM];

    // The incoming bank row, split into the CH_PER_FILL tile rows it carries.
    // Byte i of a bank row is smem_rd_data_q[8*i +: 8], and byte j of tile row
    // c is byte c*DIM + j of the row — the same little-endian byte order the
    // array's w_row_data_q / a_row_data_q use.
    logic [CHUNK_W-1:0] fill_chunk [CH_PER_FILL];
    genvar gf;
    generate
    for (gf = 0; gf < CH_PER_FILL; gf++) begin : g_fill_chunk
        assign fill_chunk[gf] = smem_rd_data_q[gf*CHUNK_W +: CHUNK_W];
    end
    endgenerate

    // ---- slot state --------------------------------------------------------
    logic [SLOTS-1:0]  slot_busy_q;       // held: fill start .. stream end
    logic [SLOTS-1:0]  slot_ready_q;      // operands resident (the start gate)
    logic [SLOTS-1:0]  slot_streaming_q;
    logic [STRM_W-1:0] stream_cnt_q [SLOTS];
    logic [SLOT_W-1:0] w_alloc_q;
    logic [SLOT_W-1:0] a_alloc_q;

    logic [CNT_W-1:0] slots_in_use;
    always_comb begin
        slots_in_use = '0;
        for (int unsigned i = 0; i < SLOTS_I; i++) begin
            if (slot_busy_q[i]) begin
                slots_in_use = slots_in_use + CNT_ONE;
            end
        end
    end

    // ---- resident activation tile (the A-reuse compare) --------------------
    logic              a_res_valid_q;
    logic [ADDR_W-1:0] a_res_base_q;
    logic [SLOT_W-1:0] a_res_slot_q;

    logic is_tmma;
    logic is_tmemld;
    assign is_tmma   = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA);
    assign is_tmemld = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMLD);

    logic a_hit;
    assign a_hit = (A_REUSE != 0) && a_res_valid_q &&
                   (a_res_base_q == seq_cmd_q.a_base);

    logic [SLOT_W-1:0] new_a_slot;
    assign new_a_slot = a_hit ? a_res_slot_q : a_alloc_q;

    // ---- admit queue -------------------------------------------------------
    logic               aq_head_valid_q;
    logic [ENTRY_W-1:0] aq_head_data_q;
    logic               aq_full_q;

    tensor_pkg::tensor_cmd_t aq_cmd;
    logic [SLOT_W-1:0]       aq_w_slot;
    logic [SLOT_W-1:0]       aq_a_slot;
    logic                    aq_uses_slot;
    assign aq_cmd       = aq_head_data_q[CMD_W-1:0];
    assign aq_w_slot    = aq_head_data_q[CMD_W +: SLOT_W];
    assign aq_a_slot    = aq_head_data_q[CMD_W+SLOT_W +: SLOT_W];
    assign aq_uses_slot = aq_head_data_q[CMD_W+2*SLOT_W];

    // ---- fill state --------------------------------------------------------
    logic              fill_go_q;       // decided last cycle: the first read
    logic              fill_active_q;   // fill cycles after the first read
    logic [IDX_W-1:0]  fill_cnt_q;
    logic [SLOT_W-1:0] fill_wslot_q;
    logic [SLOT_W-1:0] fill_aslot_q;
    logic              fill_reuse_q;
    logic [ADDR_W-1:0] fill_a_base_q;
    logic [ADDR_W-1:0] fill_b_base_q;
    logic              tmemld_pending_q;

    // The fill engine's position, driven in the address generator section
    // below: whether it presents a read this cycle, and whether that read is
    // the fill's last. Declared here because the startability test reads them.
    logic fill_run;
    logic fill_last;

    // The engine will present no already-decided read NEXT cycle: it is idle,
    // or the fill it is running is on its last read this cycle. Deciding here
    // lands the next fill's first read on the cycle after that last read, which
    // is the same one-cycle spacing the undivided engine produced — and lands
    // the DECISION on the very cycle the undivided engine would have taken the
    // op, so nothing upstream of the split moves.
    logic fill_free;
    assign fill_free = !fill_run || fill_last;

    // Startability, mirroring compute_stage_fill_startable(): an op waiting at
    // the arrival head, the previous fill's last read retiring, no TMEMLD burst
    // still owed on the same read ports, and — for an op that uses the buffer
    // — a free pair slot. The two capacity terms are RTL-only and never fire
    // in a correctly sized cluster (see the header's ADMIT_DEPTH note).
    logic fill_startable;
    assign fill_startable = seq_valid_q
                         && fill_free
                         && !tmemld_pending_q
                         && !aq_full_q
                         && !inflight_full_q
                         && (!is_tmma || (slots_in_use < CNT_SLOTS));

    // A TMMA's fill additionally needs the read-port grant COMMITTED; TMEMLD
    // and TMEMZ are admitted without it (TMEMLD acquires it for its burst
    // later, TMEMZ never touches the scratchpad).
    logic admit_ok;
    logic admit_fire;
    assign admit_ok   = fill_startable && (!is_tmma || smem_owned_q);
    assign admit_fire = admit_ok && tick_en;
    assign seq_take   = admit_fire;

    logic str_take_fire;
    assign str_take_fire = str_take && tick_en;

    // Head bypass: an op admitted into an empty queue is presented this cycle.
    logic admit_bypass;
    logic aq_push;
    logic aq_pop;
    assign admit_bypass = admit_fire && !aq_head_valid_q;
    assign aq_push      = admit_fire && !(admit_bypass && str_take_fire);
    assign aq_pop       = str_take_fire && aq_head_valid_q;

    assign str_valid     = aq_head_valid_q || admit_bypass;
    assign str_cmd       = aq_head_valid_q ? aq_cmd       : seq_cmd_q;
    assign str_w_slot    = aq_head_valid_q ? aq_w_slot    : w_alloc_q;
    assign str_a_slot    = aq_head_valid_q ? aq_a_slot    : new_a_slot;
    assign str_uses_slot = aq_head_valid_q ? aq_uses_slot : is_tmma;
    assign str_ready     = !str_uses_slot || slot_ready_q[str_w_slot];

    logic [ENTRY_W-1:0] aq_push_data;
    assign aq_push_data = {is_tmma, new_a_slot, w_alloc_q, seq_cmd_q};

    // The queue's own occupancy outputs are unused: admission is gated on
    // full_q, and nothing downstream counts admitted ops.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(ADMIT_DEPTH+1)-1:0] aq_size_q;
    logic [$clog2(ADMIT_DEPTH+1):0]   aq_pushes_q;
    /* verilator lint_on UNUSEDSIGNAL */

    fifo_reg #(
        .WIDTH(ENTRY_W),
        .DEPTH(ADMIT_DEPTH)
    ) u_admit (
        .clk         (clk),
        .rst_n       (rst_n),
        .push        (aq_push),
        .push_data   (aq_push_data),
        .head_valid_q(aq_head_valid_q),
        .head_data_q (aq_head_data_q),
        .full_q      (aq_full_q),
        .size_q      (aq_size_q),
        .pushes_q    (aq_pushes_q),
        .pop         (aq_pop),
        .stall       (stall)
    );

    // ---- fill address generator -------------------------------------------
    // Every leg here is a fill REGISTER. The decision cycle captured the whole
    // descriptor, so the first read — which is fill_go_q's cycle, read index 0,
    // the weight tile's low bank row — needs nothing from the arrival head or
    // from the admission cone.
    logic fill_decide;
    assign fill_decide = admit_fire && is_tmma;
    assign fill_run    = fill_go_q || fill_active_q;

    logic [IDX_W-1:0]  fill_idx;
    logic [IDX_W-1:0]  fill_last_idx;
    assign fill_idx      = fill_go_q ? '0 : fill_cnt_q;
    assign fill_last_idx = fill_reuse_q ? IDX_LAST_REUSE : IDX_LAST_FULL;
    assign fill_last     = fill_run && (fill_idx == fill_last_idx);

    // Phase and half fall straight out of the read index: FETCH_PER_TILE is a
    // power of two, so index bit HALF_W selects the phase (0 = B, 1 = A) and
    // the low bits are the bank row within the tile.
    logic              fill_is_a;
    logic [HALF_W-1:0] fill_half;
    assign fill_is_a = fill_idx[IDX_W-1];
    assign fill_half = fill_idx[HALF_W-1:0];

    // The first covering bank row of the tile, then one row per elapsed cycle.
    // Masking the low ROW_SH bits is the honest arithmetic; the operand rule
    // makes every base already a multiple of ROW_BYTES.
    // UNUSEDSIGNAL waiver: the low ROW_SH bits of fill_tile_base are the
    // within-bank-row offset, which the mask below deliberately discards.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [ADDR_W-1:0]   fill_tile_base;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [ROWSEL_W-1:0] fill_row_sel;
    logic [ADDR_W-1:0]   fill_addr;
    assign fill_tile_base = fill_is_a ? fill_a_base_q : fill_b_base_q;
    assign fill_row_sel   = fill_tile_base[ADDR_W-1:ROW_SH]
                          + {{(ROWSEL_W-HALF_W){1'b0}}, fill_half};
    assign fill_addr      = {fill_row_sel, {ROW_SH{1'b0}}};

    // ---- TMEMLD burst ------------------------------------------------------
    logic burst_fire;
    assign burst_fire = str_take_fire && str_valid &&
                        (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // A fill and a burst are structurally exclusive (see the header), so no
    // arbitration exists here — only a mux.
    assign smem_rd_en   = tick_en && (fill_run || burst_fire);
    assign smem_rd_addr = fill_run ? fill_addr : str_cmd.a_base;

    // ---- ownership request / grant (spec §5.7) -----------------------------
    // (a) a TMEMLD that is next to start, through and including its burst
    //     cycle; (b) a fill staged or in progress; (c) a fill that could be
    //     decided this cycle but for the grant.
    logic                   nxt_valid;
    tensor_pkg::tensor_op_e nxt_op;
    assign nxt_valid = aq_head_valid_q || seq_valid_q;
    assign nxt_op    = aq_head_valid_q ? aq_cmd.op : seq_cmd_q.op;

    // Clause (a) is qualified by start_gap so that "next to start" means the
    // sequencer's START cursor, not this unit's admit head — the two differ by
    // the commit lead (see the START CURSOR note in the header). Clauses (b)
    // and (c) read fill state, which has no lead, and are unqualified. Clause
    // (b) reads fill_run rather than fill_active_q so that it covers the staged
    // cycle — the fill's first read — which clause (c) no longer reaches.
    logic needs_smem;
    assign needs_smem = (nxt_valid && !start_gap &&
                         (nxt_op == tensor_pkg::TENSOR_OP_TMEMLD))
                     || fill_run
                     || (fill_startable && is_tmma);
    assign smem_req = needs_smem;

    logic grant_set;
    logic grant_clr;
    assign grant_set = !smem_owned_q && needs_smem && !smem_port_busy_q;
    assign grant_clr =  smem_owned_q && !needs_smem;
    assign smem_acquire = grant_set && tick_en;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            smem_owned_q <= 1'b0;
        end else if (tick_en) begin
            if (grant_set) begin
                smem_owned_q <= 1'b1;
            end else if (grant_clr) begin
                smem_owned_q <= 1'b0;
            end
        end
    end

    // ---- fill sequencing ---------------------------------------------------
    // fill_go_q is the decide/act flop: a decision made this cycle presents its
    // first read the next one, and the run counter picks up from there.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_go_q        <= 1'b0;
            fill_active_q    <= 1'b0;
            fill_cnt_q       <= '0;
            tmemld_pending_q <= 1'b0;
        end else if (tick_en) begin
            fill_go_q <= fill_decide;
            if (fill_go_q) begin
                fill_active_q <= (fill_last_idx != '0);
                fill_cnt_q    <= IDX_ONE;
            end else if (fill_active_q) begin
                fill_cnt_q <= fill_cnt_q + IDX_ONE;
                if (fill_last) begin
                    fill_active_q <= 1'b0;
                end
            end
            // At most one TMEMLD is ever outstanding here: admitting one blocks
            // every subsequent admit until its burst is taken, so the set and
            // clear arms below cannot both fire in one cycle.
            if (aq_push && is_tmemld) begin
                tmemld_pending_q <= 1'b1;
            end else if (burst_fire) begin
                tmemld_pending_q <= 1'b0;
            end
        end
    end

    // The whole fill descriptor, captured on the DECISION cycle: it is the only
    // source the address generator and the write pipeline have from the first
    // read onward, which is what keeps the admission cone out of both.
    //
    // no-reset: the descriptor is only consumed while fill_go_q or
    // fill_active_q (both reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && fill_decide) begin
            fill_wslot_q  <= w_alloc_q;
            fill_aslot_q  <= new_a_slot;
            fill_reuse_q  <= a_hit;
            fill_a_base_q <= seq_cmd_q.a_base;
            fill_b_base_q <= seq_cmd_q.b_base;
        end
    end

    // ---- fill write pipeline ----------------------------------------------
    // The bank row addressed on cycle k arrives on smem_rd_data_q during k+1,
    // so its destination travels one cycle behind the address generator.
    logic              fill_wr_valid_q;
    logic [SLOT_W-1:0] fill_wr_slot_q;
    logic              fill_wr_is_a_q;
    logic [HALF_W-1:0] fill_wr_half_q;

    // One physical copy of the §2.2 key per crossbar output chunk. The key
    // selects all CH_PER_FILL 128-bit chunk muxes at once, so a single register
    // would drive CH_PER_FILL*CHUNK_W LUT select inputs and the fitter will not
    // duplicate a register it can share; the attribute keeps the copies apart
    // so each drives one mux. There is no other copy: the key has no consumer
    // on the read side at all.
    (* altera_attribute = "-name DONT_MERGE_REGISTER ON" *)
    logic [SWZ_W-1:0]  fill_wr_key_x_q [CH_PER_FILL];

    logic [SWZ_W-1:0]  fill_wr_key_d;
    assign fill_wr_key_d = fill_is_a
                         ? fill_a_base_q[SWZ_SH+SWZ_W-1:SWZ_SH]
                         : fill_b_base_q[SWZ_SH+SWZ_W-1:SWZ_SH];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_wr_valid_q <= 1'b0;
        end else if (tick_en) begin
            fill_wr_valid_q <= fill_run;
        end
    end

    // no-reset: the write descriptor is only consumed while fill_wr_valid_q
    // (reset) is set. The §2.2 key travels with it, so by the data-return cycle
    // it is a register — nothing on the write path reaches back into
    // tensor_cmd_fe.
    always_ff @(posedge clk) begin
        if (tick_en && fill_run) begin
            fill_wr_slot_q <= fill_is_a ? fill_aslot_q : fill_wslot_q;
            fill_wr_is_a_q <= fill_is_a;
            fill_wr_half_q <= fill_half;
            for (int unsigned i = 0; i < CH_PER_FILL; i++) begin
                fill_wr_key_x_q[i] <= fill_wr_key_d;
            end
        end
    end

    // ---- fill write crossbar: §2.2 normalization -------------------------
    // The landing bank row is permuted into LOGICAL row order before it is
    // stored, so the buffer is logical-indexed and the read side needs no key.
    //
    // This is only possible because swz(r) = (r & 8) | ((r & 7) ^ T) PRESERVES
    // BIT 3: one physical bank row's CH_PER_FILL chunks are exactly one
    // aligned group of CH_PER_FILL logical rows, internally permuted and never
    // spilling into the other group. So the normalization is a
    // key-controlled permutation WITHIN the landing row — no cross-row
    // movement, no second write port, no change to the fill's address walk.
    //
    // Logical row (group, k) lives at physical sub-chunk k ^ T of its group,
    // and the permutation is an involution, so one XOR-indexed select does it.
    // Each output chunk indexes its OWN copy of the key (see the capture block)
    // so the select fanout is one mux per register.
    logic [CHUNK_W-1:0] xbar_chunk [CH_PER_FILL];
    genvar gx;
    generate
    for (gx = 0; gx < CH_PER_FILL; gx++) begin : g_xbar
        localparam int             XI   = gx;
        localparam logic [SUB_W-1:0] XIDX = XI[SUB_W-1:0];
        assign xbar_chunk[gx] = fill_chunk[XIDX ^ fill_wr_key_x_q[gx]];
    end
    endgenerate

    genvar gs;
    genvar gc;
    generate
    for (gs = 0; gs < SLOTS_I; gs++) begin : g_slot
        localparam int                SI   = gs;
        localparam logic [SLOT_W-1:0] SIDX = SI[SLOT_W-1:0];

        for (gc = 0; gc < DIM_I; gc++) begin : g_chunk
            localparam int                CI    = gc;
            localparam int                CHALF = CI / CH_PER_FILL;
            localparam int                CSUB  = CI % CH_PER_FILL;
            localparam logic [HALF_W-1:0] CHALF_V = CHALF[HALF_W-1:0];

            logic w_wr_en;
            logic a_wr_en;
            assign w_wr_en = fill_wr_valid_q && !fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (fill_wr_half_q == CHALF_V);
            assign a_wr_en = fill_wr_valid_q &&  fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (fill_wr_half_q == CHALF_V);

            // gc is the LOGICAL row: CHALF is its group (== the physical bank
            // row's group, since the swizzle preserves bit 3) and CSUB its
            // index within that group, taken off the normalizing crossbar.
            //
            // no-reset: a tile row is only read out of a slot whose fill has
            // written it, which slot_ready_q (reset) gates.
            always_ff @(posedge clk) begin
                if (tick_en && w_wr_en) begin
                    wbuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
            always_ff @(posedge clk) begin
                if (tick_en && a_wr_en) begin
                    abuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
        end
    end
    endgenerate

    // ---- slot lifetime, allocation, A residency ---------------------------
    // A slot is claimed on the cycle its fill is DECIDED and held until its
    // operand stream ends at S + DIM (the weight run is [S, S+DIM-1] and the
    // activation run
    // [S+1, S+DIM]; the in-array traversal holds no operand here). The stream
    // countdown is loaded on the sequencer's take, which IS S.
    //
    // no-reset: stream_cnt_q is the one register in this block without a reset
    // arm — it is only consumed while slot_streaming_q (reset) is set, and the
    // take that sets that bit loads it in the same cycle.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            slot_busy_q      <= '0;
            slot_ready_q     <= '0;
            slot_streaming_q <= '0;
            w_alloc_q        <= '0;
            a_alloc_q        <= '0;
            a_res_valid_q    <= 1'b0;
        end else if (tick_en) begin
            for (int unsigned i = 0; i < SLOTS_I; i++) begin
                if (slot_streaming_q[i]) begin
                    if (stream_cnt_q[i] == '0) begin
                        slot_streaming_q[i] <= 1'b0;
                        slot_busy_q[i]      <= 1'b0;
                        slot_ready_q[i]     <= 1'b0;
                    end else begin
                        stream_cnt_q[i] <= stream_cnt_q[i] - STRM_ONE;
                    end
                end
            end
            if (fill_decide) begin
                slot_busy_q[w_alloc_q]  <= 1'b1;
                slot_ready_q[w_alloc_q] <= 1'b0;
                w_alloc_q <= (w_alloc_q == SLOT_LAST) ? '0
                                                      : (w_alloc_q + SLOT_ONE);
                if (!a_hit) begin
                    a_alloc_q <= (a_alloc_q == SLOT_LAST) ? '0
                                                          : (a_alloc_q + SLOT_ONE);
                end
                a_res_valid_q <= 1'b1;
            end
            // The last fill read retires this cycle, so the operands are
            // resident from the next one.
            if (fill_last) begin
                slot_ready_q[fill_wslot_q] <= 1'b1;
            end
            if (str_take_fire && str_uses_slot) begin
                slot_streaming_q[str_w_slot] <= 1'b1;
                stream_cnt_q[str_w_slot]     <= STRM_LAST;
            end
        end
    end

    // no-reset: a_res_base_q / a_res_slot_q are only consumed while
    // a_res_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && fill_decide) begin
            a_res_base_q <= seq_cmd_q.a_base;
            a_res_slot_q <= new_a_slot;
        end
    end

    // str_ready THREE cycles early: from fill_lead_idx onward the fill makes
    // its slot resident within RD_LEAD cycles. The three-cycle read-out obliges
    // the stream sequencer to drive the weight index three cycles ahead of the
    // array beat, so this — not str_ready — is what its start decision leads
    // on. The index is a compile-time constant of the fill's length (see
    // LEAD_IDX_*), clamped at 0 so a fill shorter than the lead is announced
    // from its very first read and never from the decide cycle.
    logic [IDX_W-1:0] fill_lead_idx;
    assign fill_lead_idx = fill_reuse_q ? LEAD_IDX_REUSE : LEAD_IDX_FULL;
    assign str_ready_next3 = str_ready
                          || (str_uses_slot && fill_run &&
                              (fill_wslot_q == str_w_slot) &&
                              (fill_idx >= fill_lead_idx));

    // ---- read-out window guard (elaboration time) --------------------------
    // The read-out has NO read-during-write forwarding path, and this block is
    // what makes that safe to rely on: it re-derives the window arithmetic from
    // the elaborated parameters and fails the build if any operand beat would
    // be muxed on a cycle its row is still on the SMEM return bus.
    //
    // Measuring everything from a fill's DECIDE cycle F: read g is presented at
    // F+1+g, its row is on smem_rd_data_q during F+2+g, and it is in the flop
    // array from F+3+g (GRD_FLOP_LAG). The earliest start is
    // S = F + 1 + lead_idx + RD_LEAD, weight beat r muxes at S+r-1 and
    // activation beat i at S+i, and group h of a tile is first muxed by its
    // lowest row, r = h*CH_PER_FILL. A group's margin therefore grows by
    // CH_PER_FILL-1 per h, so h = 0 is the worst case in every family and four
    // scalar checks cover the whole table:
    //
    //   full fill,  B lo   S_full  - 1 - 3
    //   full fill,  A lo   S_full      - (3 + FETCH_PER_TILE)
    //   reuse fill, B lo   S_reuse - 1 - 3
    //   reuse fill, A lo   the A tile comes from the PREVIOUS full fill, whose
    //                      A phase landed at F_prev+3+FETCH_PER_TILE while this
    //                      fill cannot be decided before F_prev+2*FETCH_PER_TILE
    //
    // A negative minimum means some beat needs the bypass. All four are >= 0 at
    // the shipped geometry, two of them exactly 0 — which is why this is a
    // guard and not a comment.
    localparam int GRD_FLOP_LAG = 3;
    localparam int GRD_S_FULL   = 1 + LEAD_IDX_F_I + RD_LEAD;
    localparam int GRD_S_REUSE  = 1 + LEAD_IDX_R_I + RD_LEAD;

    localparam int GRD_M_FULL_B  = GRD_S_FULL - 1 - GRD_FLOP_LAG;
    localparam int GRD_M_FULL_A  = GRD_S_FULL - (GRD_FLOP_LAG + FETCH_PER_TILE);
    localparam int GRD_M_REUSE_B = GRD_S_REUSE - 1 - GRD_FLOP_LAG;
    localparam int GRD_M_REUSE_A = (2 * FETCH_PER_TILE + GRD_S_REUSE)
                                 - (GRD_FLOP_LAG + FETCH_PER_TILE);

    localparam int GRD_M_FULL  = (GRD_M_FULL_B  < GRD_M_FULL_A)
                               ?  GRD_M_FULL_B  :  GRD_M_FULL_A;
    localparam int GRD_M_REUSE = (GRD_M_REUSE_B < GRD_M_REUSE_A)
                               ?  GRD_M_REUSE_B :  GRD_M_REUSE_A;
    localparam int GRD_MARGIN  = (GRD_M_FULL < GRD_M_REUSE)
                               ?  GRD_M_FULL :  GRD_M_REUSE;

    // The static assert is an instance of a module that does not exist, so a
    // violated guard fails elaboration with the assertion's NAME as the tool
    // diagnostic. The idiom is chosen empirically, the way the whole
    // synthesizable subset is (rtl_coding_standard.md § The subset is pinned
    // empirically): an elaboration $error is rejected as a SYNTAX error by
    // Quartus even when the guard holds, and every silent-arithmetic trick
    // (negative width, zero replication, division by zero) is accepted by at
    // least one frontend. A missing module is legal in all three when the
    // branch is not taken and fatal in both AUTHORITIES when it is — Verilator
    // MODMISSING, Quartus error 12006. The yosys smoke is a read_verilog PARSE
    // and does not resolve instances, so it is inert here, which is within its
    // stated role.
    generate
    if (GRD_MARGIN < 0) begin : g_rdw_guard
        tensor_stage_read_out_window_requires_bypass u_static_assert ();
    end
    endgenerate

    // ---- array-facing read-out: INDEX CAPTURE stage (cycle X) --------------
    // The port's own address registers. w_rd_* / a_rd_* arrive combinationally
    // — the synchronous-RAM ren/raddr shape — and are consumed by NOTHING ELSE
    // in this unit, so the cross-module leg out of tensor_seq's beat counters
    // and slot mux ends in a flop and the SELECT cone below starts from
    // registers on both of its sides. That is the whole point of the third
    // read-out stage; see the header.
    logic              w_rd_en0_q;
    logic              a_rd_en0_q;
    logic [SLOT_W-1:0] w_rd_slot_q;
    logic [ROW_W-1:0]  w_rd_row_q;
    logic [SLOT_W-1:0] a_rd_slot_q;
    logic [ROW_W-1:0]  a_rd_row_q;

    // no-reset: the captured index is only consumed while the matching
    // *_rd_en0_q (reset, below) is set, and that bit is set only by the cycle
    // that loaded it.
    always_ff @(posedge clk) begin
        if (tick_en && w_rd_en) begin
            w_rd_slot_q <= w_rd_slot;
            w_rd_row_q  <= w_rd_row;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en) begin
            a_rd_slot_q <= a_rd_slot;
            a_rd_row_q  <= a_rd_row;
        end
    end

    // ---- array-facing read-out: SELECT stage (cycle X+1) -------------------
    // Pure index decode off the captured address, and NOTHING ELSE. The buffer
    // holds tile rows in LOGICAL order (the §2.2 un-permutation happens on the
    // fill write path, above), so this stage carries no key, no XOR, no
    // forwarding compare and no dependence on anything outside its own two
    // registers. That is the whole cone that terminates in w_rd_sel_q, and
    // keeping it this thin is the point of both the capture stage ahead of it
    // and the empty read-during-write window proved in the header.
    logic [SLOTS*DIM-1:0]   w_rd_sel_q;
    logic [SLOTS*DIM-1:0]   a_rd_sel_q;
    logic                   w_rd_en1_q;
    logic                   a_rd_en1_q;

    logic [SLOTS*DIM-1:0]   w_sel_oh;
    logic [SLOTS*DIM-1:0]   a_sel_oh;
    always_comb begin
        w_sel_oh = '0;
        a_sel_oh = '0;
        w_sel_oh[{w_rd_slot_q, w_rd_row_q}] = 1'b1;
        a_sel_oh[{a_rd_slot_q, a_rd_row_q}] = 1'b1;
    end

    // The read-out's three enable stages: *_rd_en0_q qualifies the captured
    // index during SELECT, *_rd_en1_q qualifies the select vectors during MUX,
    // and *_rd_valid_q qualifies the data on the port.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_rd_en0_q         <= 1'b0;
            a_rd_en0_q         <= 1'b0;
            w_rd_en1_q         <= 1'b0;
            a_rd_en1_q         <= 1'b0;
            w_rd_valid_q       <= 1'b0;
            a_rd_valid_q       <= 1'b0;
            burst_data_valid_q <= 1'b0;
        end else if (tick_en) begin
            w_rd_en0_q         <= w_rd_en;
            a_rd_en0_q         <= a_rd_en;
            w_rd_en1_q         <= w_rd_en0_q;
            a_rd_en1_q         <= a_rd_en0_q;
            w_rd_valid_q       <= w_rd_en1_q;
            a_rd_valid_q       <= a_rd_en1_q;
            burst_data_valid_q <= burst_fire;
        end
    end

    // no-reset: the select vectors are only consumed while the matching
    // *_rd_en1_q (reset) is set, and that bit is set only by the cycle that
    // loaded them.
    always_ff @(posedge clk) begin
        if (tick_en && w_rd_en0_q) begin
            w_rd_sel_q <= w_sel_oh;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en0_q) begin
            a_rd_sel_q <= a_sel_oh;
        end
    end

    // ---- array-facing read-out: MUX stage (cycle X+2) ----------------------
    // Flat one-hot AND-OR straight off the select flops and the buffer, with
    // nothing folded in beside it: the SMEM return bus is not a source here,
    // because no operand beat is ever muxed on the cycle its row is still on
    // that bus (the header's window table). The §2.2 key does not appear on the
    // read side at all — it is spent entirely on the fill write crossbar.
    logic [CHUNK_W-1:0] w_rd_mux;
    logic [CHUNK_W-1:0] a_rd_mux;
    always_comb begin
        w_rd_mux = '0;
        a_rd_mux = '0;
        for (int unsigned s = 0; s < SLOTS_I; s++) begin
            for (int unsigned c = 0; c < DIM_I; c++) begin
                w_rd_mux = w_rd_mux |
                    ({CHUNK_W{w_rd_sel_q[s*DIM_I + c]}} & wbuf_q[s][c]);
                a_rd_mux = a_rd_mux |
                    ({CHUNK_W{a_rd_sel_q[s*DIM_I + c]}} & abuf_q[s][c]);
            end
        end
    end

    // no-reset: w_rd_data_q / a_rd_data_q are only consumed when the matching
    // *_rd_valid_q (reset) is set.
    always_ff @(posedge clk) begin
        if (tick_en && w_rd_en1_q) begin
            w_rd_data_q <= w_rd_mux;
        end
    end
    always_ff @(posedge clk) begin
        if (tick_en && a_rd_en1_q) begin
            a_rd_data_q <= a_rd_mux;
        end
    end

endmodule
