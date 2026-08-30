// tensor_stage — the tensor orchestrator's operand staging buffer and SMEM
// streamer (spec §4.6.1, §5.7). It owns the tile-pair slots, the fill
// scheduler and its address generator, the SMEM read-port ownership request,
// the TMEMLD burst bypass, the start gate, and the array-facing read-out, with
// the §2.2 intra-tile XOR row swizzle undone on the fill write path so the
// buffer is logical-indexed.
//
// Sim mirror: TensorUnit (sim/src/timing/tensor_unit.cpp). Field for field —
//   compute_stage_fill_startable()  -> fill_startable
//   compute_stage_fetch_cycles()    -> FILL_READS (both tiles, every fill)
//   compute_tile_fetches()          -> FETCH_PER_TILE (fixed by the operand
//                                      rule; see "Fixed-length fill" below)
//   fill_read_at()                  -> fill_addr, the per-cycle bank-row read
//   compute_stage_slots_in_use()    -> slots_in_use / slot_busy_q
//   compute_needs_smem_request()    -> needs_smem / smem_req
//   FillEntry::ready_cycle          -> slot_ready_q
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
// The geometry decides it. A fill read is a WHOLE aligned bank row: 16 banks x
// 32 b = 512 bits landing in one cycle (spec §4.6.1's full-bandwidth fetch),
// and the fill schedule is pinned with no drain slack — the read cannot be
// spread over extra cycles. An M10K in simple-dual-port mode tops out at a x40
// port, so a 512-bit write would need ~13 blocks ganged purely for width, on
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
// read-port grant committed, which slot does it land in — is a wide cone
// rooted in tensor_cmd_fe's head flops. ACTING on that decision drives the
// scratchpad address port and loads the read-out select. Both in one cycle does
// not fit 6.667 ns under cluster placement: the decision cone plus the
// sequencer's candidate mux into the SELECT flops was the dominant violating
// family of the cluster fit. So the two are split by a flop.
//
//   cycle k    (DECIDE)  admit the op — seq_take, the admit-queue push, the
//                        TMEMLD block, the slot claim, the round-robin
//                        advance, and the whole fill descriptor (slot, both
//                        bases) — and set fill_go_q. No scratchpad read.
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
// FETCH_PER_TILE = 4 aligned bank-row reads — the whole point of keeping C1 is
// that the fill length never varies and the address generator is a fixed-count
// walk. EVERY fill fetches BOTH tiles: exactly FILL_READS = 2*FETCH_PER_TILE
// = 8 aligned bank-row reads, one per cycle, on consecutive cycles from the
// cycle after its decision, in the pinned order:
//
//   phase B — the weight tile's bank rows, ascending from
//             floor(b_base / ROW_BYTES) * ROW_BYTES
//   phase A — the activation tile's bank rows, ascending, same rule
//
// The read presented on fill cycle k is thus fully determined by k and the two
// bases — exactly what fill_read_at() computes in the timing model. There is no
// residency compare and no shortened fill: an incoming TMMA whose activation
// base equals the previous one's refetches it like any other. Skipping that
// refetch would mean caching CONTENT under an ADDRESS match, which nothing in
// the machine invalidates — not an SMEM write, not a barrier, not a launch
// boundary — so its correctness would rest on a software convention the
// hardware cannot check. Reuse worth having is weight-side reuse in the
// (weight-stationary) array, expressed as an ISA-visible contract.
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
// which the decide/act split places at DECIDE + FILL_READS + 1. The array
// consumes rows in the SAME order the fill fetched them and at 1 row/cycle,
// while a fill delivers CH_PER_FILL = 4 rows per cycle, so consumption can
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
// FILL_READS - TENSOR_RD_LEAD, clamped at 0, and S is TENSOR_RD_LEAD cycles
// after that — so S = F + FILL_READS + 1 whenever the clamp is inactive.
//
// A LOGICAL group is not always fetched by the landing row of the same index:
// the §2.2 key remaps a landing row's group by K = key[SWZ_W-1:SUB_W] (0 or 1
// at this geometry — see the normalization section below), so logical group g
// of a tile arrives on the fill read carrying physical bank row g ^ K, up to
// K_MAX = 2^(HALF_W-1) - 1 = 1 cycle later than g's own index. The table takes
// that worst case, and so does the guard.
//
//   fill (FILL_READS = 8; lookahead from F+6, so S = F+9). Logical group g is
//   first muxed by its lowest row, r = g*CH_PER_FILL, so a group's margin
//   grows by CH_PER_FILL - 1 per g and group 0 is the worst case in both
//   phases:
//     B g0  read F+2  bus F+3   flops F+4   first mux S-1  = F+8   (margin 4)
//     B g3  read F+4  bus F+5   flops F+6   first mux S+11 = F+20  (margin 14)
//     A g0  read F+6  bus F+7   flops F+8   first mux S    = F+9   (margin 1)
//     A g3  read F+8  bus F+9   flops F+10  first mux S+12 = F+21  (margin 11)
//
// EVERY WINDOW IS A FLOP READ, so THERE IS NO READ-DURING-WRITE BYPASS. The
// buffer is the only source the read-out muxes; the SMEM return bus is not
// wired into it.
//
// A MUX cycle is pinned to the array beat, so making the read-out deeper moves
// the INDEX earlier and leaves the MUX where it was — the fill walk and the
// beats that read it hold their relative positions, and the A group-0 beat is
// the one that sits closest to its own fill read. It is the fill's LENGTH, not
// the read-out depth, that sets these margins: A group 0 is read
// FETCH_PER_TILE - K_MAX cycles before the fill ends and muxed at S, so its
// margin is FETCH_PER_TILE - 2 - K_MAX.
//
// A margin this thin is why this is not left as a comment: the arithmetic
// above is re-derived from the elaborated parameters and enforced by an
// elaboration-time guard (see the read-out window guard, below), which fails
// the build rather than silently reading a stale flop if FETCH_PER_TILE, the
// fill walk or TENSOR_RD_LEAD ever moves a beat back onto the bus-only cycle.
// Restoring forwarding is then a deliberate act with a diagnostic pointing at
// it, not an omission discovered in silicon.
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
// THE LOOKAHEAD BOTTOMS OUT AT THE FILL'S FIRST READ. A fill of FILL_READS
// reads is resident at F+FILL_READS+1, so a lookahead of TENSOR_RD_LEAD wants
// to assert at F+FILL_READS+1-TENSOR_RD_LEAD, i.e. from read index
// FILL_READS-TENSOR_RD_LEAD. Index -1 would name the DECIDE cycle F, and
// asserting there would carry the admission cone into the sequencer's start
// decision and back into the SELECT flops — the exact path the decide/act split
// exists to cut. So the index CLAMPS AT 0: a fill shorter than the lead is
// announced from its first read F+1 and never from F, at the cost of one cycle
// on a residency-bound start. At the shipped geometry FILL_READS = 8 exceeds
// TENSOR_RD_LEAD = 3, so the clamp is inactive and no start pays that cycle;
// the clamp is the guard for a geometry where it would not be.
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
// THE ENABLING FACT is that the permutation ACTS INDEPENDENTLY ON THE HIGH AND
// LOW HALVES OF THE ROW INDEX: bit 3 is preserved outright, and the key XOR
// splits along the CH_PER_FILL boundary. Write a logical row as
// (g, k) — group g = r / CH_PER_FILL, position k = r % CH_PER_FILL — and the
// permutation as key T:
//
//     g lives in physical bank row  g ^ K,   K = T[SWZ_W-1:SUB_W]
//     k lives at sub-chunk          k ^ T[SUB_W-1:0]  of that row
//
// So one physical bank row carries exactly one ALIGNED GROUP of CH_PER_FILL
// logical rows — permuted among themselves, never spilling into another group
// — and normalization is a key-controlled permutation strictly WITHIN the
// landing row. A bank row narrower than the 8-row swizzle group also carries a
// GROUP REMAP: the landing row of index h holds logical group h ^ K, not group
// h, so the write enables compare the REMAPPED group while the crossbar XORs
// only the low SUB_W key bits. (Where a bank row spans the whole swizzle
// group, K is an empty slice and the remap vanishes.) No cross-row movement,
// no second write port, and the fill's address walk is untouched — it still
// walks physical bank rows in the pinned order.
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
// THE KEY'S FANOUT IS ISOLATED BY REPLICATION. The key selects all CH_PER_FILL
// of the 128-bit chunk muxes at once — ~512 LUT select inputs off one register,
// which the fitter will not duplicate on its own and which was the cluster
// fit's second violating family. So the capture block writes one physical copy
// per crossbar output chunk, held apart by a Quartus DONT_MERGE_REGISTER
// attribute. Same value everywhere; only the loading is split. The group-remap
// bits ride the same copies, spreading the write-enable comparators across them
// too. No copy is kept for the read side, which reads no key at all.
//
// ---------------------------------------------------------------------
// SLOTS
//
// Capacity accounting is the spec's: SLOTS tile-PAIR slots, one claimed on the
// cycle its fill is decided and held until its operand stream ends (S + DIM),
// and a fill for a TMMA may not be decided while all of them are held. That
// count — slot_busy_q, allocated round-robin on w_alloc_q — is
// compute_stage_slots_in_use() exactly.
//
// KNOWN LIMIT AT SLOTS > 2: the startability gate reads the COUNT
// (slots_in_use < SLOTS) while the fill lands at the POINTER (w_alloc_q).
// At SLOTS = 2, strict in-order claim/release makes the free slot and the
// pointer coincide; at deeper geometries an uneven claim/release pattern can
// leave the pointer naming a still-busy slot while the count shows room.
// Growing SLOTS requires replacing the pointer with a free-slot scan (or
// proving the coincidence at the new depth). The timing model shares the
// same structure, so a violation would corrupt both identically — this is
// exactly the class of shared error only a directed L1 check can catch.
//
// The weight store and the activation store of a slot are allocated TOGETHER,
// off that one pointer: every fill fetches both tiles, so there is nothing for
// a second pointer to track. str_a_slot is kept as a distinct port because the
// two read ports are independently addressed (see the read-out section); its
// value is the pair slot.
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
//             slot, but it does need the read port later, for its
//             full-bandwidth burst, so admitting it BLOCKS every subsequent
//             fill until that burst's LAST read has passed (the non-overlap
//             rule).
//   TMEMZ   — admitted as soon as it is startable; no fill, no slot, no SMEM,
//             and it blocks nothing behind it.
//
// Admitted ops are held in a small in-order queue and presented to the stream
// sequencer as str_* — the oldest admitted, not-yet-started op, with its slots
// and its start-gate status. The queue is an rtl/common/fifo_reg with ONE
// addition: a head bypass, so an op admitted into an empty queue is presented
// the SAME cycle rather than the next. That is not cosmetic. A TMEMZ accepted
// at cycle A reaches the arrival head at A+1 and must be admitted AND taken
// at A+1 (S = A+1, its single TMEM write presented at S+2 = A+3) — the
// tightest schedule the architecture produces, and the one tensor_cmd_fe's
// header pins — so admit and start must be able to land on the same cycle. Both bypass sources are
// flop outputs; the mux is a first-word-fall-through admission path, not
// combinational forward data.
//
// ADMIT_DEPTH sizing. The timing model's filled_ prefix is unbounded, so a
// queue that is too shallow would delay a fill the model runs early. It cannot
// change any start cycle once ADMIT_DEPTH >= FILL_READS + 2: when the queue is
// full and its head starts at T, the op admitted in its place decides its fill
// at T+1, reads from T+2 and is resident at T+2+FILL_READS, while the
// ADMIT_DEPTH-1 ops still ahead of it occupy that many distinct start cycles,
// so it cannot start before T+ADMIT_DEPTH anyway. The default 12 carries margin
// over the required 10.
//
// tensor_cmd_fe's INFLIGHT_DEPTH bounds taken-but-not-completed ops and must
// therefore be at least ADMIT_DEPTH plus the started-but-not-completed
// population (floor(TENSOR_TMMA_LAT/DIM) + 1 = 4 TMMAs at the default
// cadence — starts in the half-open window [S, S+TENSOR_TMMA_LAT) at DIM
// spacing): 16 at these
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
// its FIRST burst cycle), a burst already running (its remaining beats), a fill
// staged or in progress, or a fill that could be decided this cycle but for the
// grant. The grant is held for the few cycles of a fill or a burst and released
// between; the FILL window, not the tile period, is the ownership window —
// FILL_READS = 8 read-port cycles per tile out of the steady state's DIM = 16,
// which with the acquire and decide cycles ahead of them is the spec's 10-cycle
// grant window inside a cold tile's 16-cycle shadow.
//
// The four clauses tile the whole decide-through-last-read window with no
// hole, which is what makes the grant safe to read under: the decide cycle is
// covered by the startable clause (it is the very condition that admitted the
// op), the staged cycle and every run cycle by the fill-in-progress clause, a
// burst's first cycle by the next-to-start clause and its remaining beats by
// the burst-running one. The release therefore lands the cycle after the last
// read, never inside a fill or a burst.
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
// THE TMEMLD BURST IS BURST_BEATS READS AND AN ASSEMBLY REGISTER. A TMEM row is
// TMEM_COLS INT32 accumulators and a bank row is BANKS words, so one move is
// BURST_BEATS = TMEM_FULL_ROW_BITS / (BANKS*32) = 2 aligned bank-row reads at
// consecutive addresses — base, then base + ROW_BYTES — presented on
// consecutive cycles from the take (spec §2.2.1, §4.6.1's move timing box).
// Writing S for the take:
//
//   S            beat 0's address (str_cmd.a_base, straight off the admitted
//                head — the take cycle is the only cycle it is legal to read
//                it) under the committed grant.
//   S+1 .. S+B-1 beats 1..B-1 off burst_run_q / burst_idx_q, addressing
//                burst_row_base_q + the beat index.
//   S+k+1        beat k's row is on smem_rd_data_q. Beats 0..B-2 are captured
//                into the ASSEMBLY REGISTER burst_hold_q; the LAST beat is not,
//                because the cluster's overwrite mux fronts the register and
//                takes that beat live off the bus.
//   S+B          the whole row exists — the held beats plus the live one — and
//                burst_data_valid_q marks exactly that cycle. This is the
//                move's CHAIN POINT and the cycle tensor_drain drives
//                tensor_mem's overwrite port.
//   S+B+1        the depth-1 overwrite port presents the write, and the op
//                completes.
//
// FILL/BURST ARBITRATION. There is none, and none is needed: the two are
// structurally exclusive. A TMEMLD is admitted only once the fill in progress
// is presenting its LAST read, and once admitted it blocks every fill until its
// burst's LAST read has been presented, so the only cycle a fill read and a
// burst could share is the admit cycle itself — and a TMEMLD's burst rides its
// START, which the sequencer orders behind the completion of the very TMMA
// whose fill that read belongs to (spec §4.6.1's strict move ordering, tens of
// cycles later). So smem_rd_en is driven by at most one of them on any cycle,
// and the fill behind a burst is first decidable at S+B — one cycle clear of
// the burst's last read, its own first read a further cycle clear.
//
// ---------------------------------------------------------------------
// FREEZE. `stall` is the REGISTERED backward global writeback-stall freeze
// — the arbiter's registered stall, high on the frozen cycle itself
// (spec §4.7). Every register is enabled by tick_en = !stall, and every
// outgoing pulse — seq_take, smem_rd_en, smem_acquire — is gated by it, so a
// frozen cycle admits nothing, fetches nothing, and neither acquires nor
// releases ownership; it re-evaluates identically once the stall clears. The
// request LEVEL smem_req is a pure function of committed state and is
// unaffected by the freeze, matching the model, where the request condition is
// recomputed on every evaluate while only the grant register is gated.
//
// IT ARRIVES AS A REPLICA VECTOR, TS_STALL_REPL bits wide, every bit carrying
// the same level on every cycle. The staging buffer is the densest clock-enable
// load in the SM — SLOTS x 2 tiles x DIM x CHUNK_W flops, thousands of CE pins
// on one wire — and a single driver of that size is not routable at 150 MHz on
// this device, so the freeze is split along the buffer's own datapath
// partition, one replica per TILE STORE:
//
//   [0 +: SLOTS]        the weight stores, replica s gating slot s's DIM rows
//   [SLOTS +: SLOTS]    the activation stores, same rule
//   [2*SLOTS]           everything else — the fill engine and its descriptor,
//                       the admit queue, the slot ledger, the burst and its
//                       assembly register, the ownership grant, the read-out
//                       ranks, and every outgoing pulse
//
// A store's DIM x CHUNK_W registers is the size class a single flop drives, and
// the split is exactly the generate loop the buffer already has, so no register
// reads two replicas and the partition costs nothing to state. Because the
// replicas are equal by construction the split is physical only: no contract
// here depends on the count, and the elaboration guard below pins it to the
// map rather than leaving it a knob.
//
// The one thing the freeze relies on the scratchpad side for: a fill read
// whose data cycle lands under a stall keeps its capture pending
// (fill_wr_valid_q holds) and writes on the first unfrozen cycle, so
// smem_rd_data_q must hold across the freeze too. It does, because the
// writeback-stall freeze is global — the banks are frozen by the same wire.
//
// GEOMETRY. DIM = 16 is fixed in v1 (the sim's config validates it), and the
// §2.2 swizzle is defined on a 4-bit row index with a 3-bit key: the fill
// crossbar's split of that key into a group remap and a within-group XOR is
// written for that shape. BANKS and SLOTS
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
    parameter int unsigned ADMIT_DEPTH = 12,
    // Freeze replicas on the `stall` port (§4.7). Fixed by the buffer's own
    // partition, not a knob: one per tile store — weight and activation, per
    // pair slot — plus one for everything else. The index map in FREEZE is
    // absolute and the guard in the body pins the value. It is a parameter
    // rather than a localparam only so the composition can name the same width
    // on its own side.
    parameter int unsigned TS_STALL_REPL = 2 * SLOTS + 1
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
    // str_valid's QUEUED half — the admit queue's head-valid flop alone,
    // without the same-cycle head-bypass. The sequencer's start-gap report
    // reads it so that the SMEM request condition stays a function of
    // committed state (tensor_seq's header, the TMEMZ derivation).
    output logic                                    str_queued,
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
    // aligned bank row per cycle, in the pinned fill order, or the consecutive
    // bank rows of a TMEMLD's full-bandwidth burst.
    output logic                                    smem_rd_en,
    output logic [tensor_pkg::SMEM_ADDR_W-1:0]      smem_rd_addr,

    // Scratchpad read data in (REGISTERED forward: the addressed bank row, one
    // cycle after its address). burst_data_valid_q qualifies it as a TMEMLD
    // burst's LAST row for the cluster to route to TMEM; a fill row is consumed
    // here.
    input  logic [BANKS*32-1:0]                     smem_rd_data_q,
    output logic                                    burst_data_valid_q,

    // TMEMLD assembly register out (REGISTERED forward: the burst beats that
    // returned BEFORE the last one, in TMEM column order — bits
    // [k*BANKS*32 +: BANKS*32] are beat k. Valid on the burst_data_valid_q
    // cycle, where the cluster's overwrite mux composes them with the live
    // last beat into one TMEM row. Its width is the burst minus its last beat;
    // at a geometry whose burst is a single read there is nothing to hold, and
    // the port degenerates to one unused bank row because a zero-width port is
    // not expressible).
    output logic [((tensor_pkg::TMEM_FULL_ROW_BITS > BANKS*32)
                   ? (tensor_pkg::TMEM_FULL_ROW_BITS - BANKS*32)
                   : (BANKS*32)) - 1:0]            burst_hold_q,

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

    // Backward control in (REGISTERED backward: producer = the writeback
    // arbiter's registered stall, asserted = "this cycle is frozen";
    // consumer = every register in this unit). One replica per tile store plus
    // one for the control state, all carrying the same bit (header).
    input  logic [TS_STALL_REPL-1:0]                stall
);

    localparam int CMD_W       = tensor_pkg::TENSOR_CMD_W;
    localparam int ADDR_W      = tensor_pkg::SMEM_ADDR_W;
    localparam int ACT_W       = tensor_pkg::TENSOR_ACT_W;

    localparam int SLOTS_I     = SLOTS;
    localparam int DIM_I       = DIM;
    localparam int SLOT_W      = $clog2(SLOTS);
    localparam int ROW_W       = $clog2(DIM);
    localparam int CHUNK_W     = DIM * ACT_W;             // 128: one tile row
    localparam int FILL_W      = BANKS * 32;              // 512: one bank row
    localparam int ROW_BYTES   = BANKS * 4;               // 64
    localparam int ROW_SH      = $clog2(ROW_BYTES);       // 6
    localparam int ROWSEL_W    = ADDR_W - ROW_SH;         // 9
    localparam int CH_PER_FILL = ROW_BYTES / DIM;         // 4 tile rows/fetch
    localparam int SUB_W       = $clog2(CH_PER_FILL);     // 2
    localparam int FETCH_PER_TILE = (DIM * DIM) / ROW_BYTES;  // 4
    // Every fill fetches both tiles, so its length is a compile-time constant.
    localparam int FILL_READS  = 2 * FETCH_PER_TILE;      // 8
    localparam int HALF_W      = $clog2(FETCH_PER_TILE);  // 2
    localparam int IDX_W       = HALF_W + 1;              // 3: fill read index
    localparam int SWZ_W       = 3;                       // §2.2 key width
    localparam int SWZ_SH      = 8;                       // T = (base >> 8) & 7
    // The §2.2 key's GROUP REMAP slice: the key bits above the within-row XOR,
    // which relabel the logical group a landing bank row carries (empty, hence
    // no remap, at a geometry whose bank row spans the whole swizzle group).
    localparam int GRP_W       = SWZ_W - SUB_W;           // 1
    localparam int CNT_W       = $clog2(SLOTS + 1);
    localparam int STRM_W      = $clog2(DIM);
    localparam int ENTRY_W     = CMD_W + SLOT_W + 1;

    // TMEMLD burst geometry (spec §2.2.1): one TMEM row is BURST_BEATS bank
    // rows, read on consecutive cycles from the take, of which HOLD_BEATS wait
    // in the assembly register — every beat but the last, which the cluster's
    // overwrite mux takes live off the return bus. Both the register and the
    // beat counter fall back to one bank row / one bit at BURST_BEATS == 1,
    // where nothing is held and a zero-width declaration is not expressible.
    // Derived from this instance's own BANKS so a parameter override stays
    // self-consistent; tensor_pkg::TENSOR_TMEMLD_BURST is the same quantity at
    // the package default, for the units that carry no BANKS parameter.
    localparam int BURST_BEATS = tensor_pkg::TMEM_FULL_ROW_BITS / FILL_W;  // 2
    localparam int BCNT_W      = (BURST_BEATS > 1) ? $clog2(BURST_BEATS) : 1;
    localparam int HOLD_BEATS  = BURST_BEATS - 1;         // 1

    // Sized constants are formed through an int localparam and a part-select:
    // a bare `(SLOTS - 1)` is a 32-bit expression and truncating it silently is
    // exactly the width sloppiness the lint gate exists to catch.
    localparam int SLOT_LAST_I  = SLOTS - 1;
    localparam int IDX_LAST_I   = FILL_READS - 1;
    localparam int STRM_LAST_I  = DIM - 1;
    localparam int BCNT_LAST_I  = BURST_BEATS - 1;

    // The lookahead index: the fill read from which the slot is resident within
    // RD_LEAD cycles. A fill is resident at DECIDE + FILL_READS + 1 and its read
    // index k runs at DECIDE + 1 + k, so the condition is
    // k >= FILL_READS - RD_LEAD. It CLAMPS AT 0 rather than reaching further
    // back: index -1 names the DECIDE cycle, and asserting there would put the
    // admission cone back inside the sequencer's start decision (the header's
    // THE LOOKAHEAD BOTTOMS OUT AT THE FILL'S FIRST READ).
    localparam int RD_LEAD      = tensor_pkg::TENSOR_RD_LEAD;
    localparam int LEAD_IDX_I   = (FILL_READS > RD_LEAD)
                                ? (FILL_READS - RD_LEAD) : 0;

    localparam logic [SLOT_W-1:0] SLOT_ONE  = {{(SLOT_W-1){1'b0}}, 1'b1};
    localparam logic [SLOT_W-1:0] SLOT_LAST = SLOT_LAST_I[SLOT_W-1:0];
    localparam logic [CNT_W-1:0]  CNT_ONE   = {{(CNT_W-1){1'b0}}, 1'b1};
    localparam logic [CNT_W-1:0]  CNT_SLOTS = SLOTS[CNT_W-1:0];
    localparam logic [IDX_W-1:0]  IDX_ONE   = {{(IDX_W-1){1'b0}}, 1'b1};
    localparam logic [IDX_W-1:0]  IDX_LAST  = IDX_LAST_I[IDX_W-1:0];
    localparam logic [IDX_W-1:0]  LEAD_IDX  = LEAD_IDX_I[IDX_W-1:0];
    localparam logic [STRM_W-1:0] STRM_ONE  = {{(STRM_W-1){1'b0}}, 1'b1};
    localparam logic [STRM_W-1:0] STRM_LAST = STRM_LAST_I[STRM_W-1:0];
    localparam logic [BCNT_W-1:0] BCNT_ONE  = {{(BCNT_W-1){1'b0}}, 1'b1};
    localparam logic [BCNT_W-1:0] BCNT_LAST = BCNT_LAST_I[BCNT_W-1:0];

    // ---- the §4.7 freeze replica map (header: FREEZE) ----------------------
    // Absolute within this unit's `stall` port: the weight stores take the low
    // SLOTS bits, the activation stores the SLOTS above them, and the control
    // state the one above those.
    localparam int unsigned TS_STALL_WBUF = 0;
    localparam int unsigned TS_STALL_ABUF = SLOTS;
    localparam int unsigned TS_STALL_CTRL = 2 * SLOTS;

    // Elaboration guard, in the house static-assert idiom: the map above is
    // absolute, so the width is fixed rather than chosen.
    localparam int BAD_TS_STALL_REPL =
        (TS_STALL_REPL != 2 * SLOTS + 1) ? 1 : 0;
    generate
    if (BAD_TS_STALL_REPL != 0) begin : g_ts_stall_repl_guard
        tensor_stage_stall_replica_count_is_fixed_by_the_map u_static_assert ();
    end
    endgenerate

    // The control state's enable, and one enable per tile store.
    logic tick_en;
    assign tick_en = !stall[TS_STALL_CTRL];

    logic [SLOTS-1:0] tick_en_w;
    logic [SLOTS-1:0] tick_en_a;
    assign tick_en_w = ~stall[TS_STALL_WBUF +: SLOTS];
    assign tick_en_a = ~stall[TS_STALL_ABUF +: SLOTS];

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
    // One round-robin pointer for the whole tile PAIR: the weight store and the
    // activation store of a slot are always filled together.
    logic [SLOT_W-1:0] w_alloc_q;

    logic [CNT_W-1:0] slots_in_use;
    always_comb begin
        slots_in_use = '0;
        for (int unsigned i = 0; i < SLOTS_I; i++) begin
            if (slot_busy_q[i]) begin
                slots_in_use = slots_in_use + CNT_ONE;
            end
        end
    end

    logic is_tmma;
    logic is_tmemld;
    assign is_tmma   = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMMA);
    assign is_tmemld = (seq_cmd_q.op == tensor_pkg::TENSOR_OP_TMEMLD);

    // ---- admit queue -------------------------------------------------------
    logic               aq_head_valid_q;
    logic [ENTRY_W-1:0] aq_head_data_q;
    logic               aq_full_q;

    tensor_pkg::tensor_cmd_t aq_cmd;
    logic [SLOT_W-1:0]       aq_slot;
    logic                    aq_uses_slot;
    assign aq_cmd       = aq_head_data_q[CMD_W-1:0];
    assign aq_slot      = aq_head_data_q[CMD_W +: SLOT_W];
    assign aq_uses_slot = aq_head_data_q[CMD_W+SLOT_W];

    // ---- fill state --------------------------------------------------------
    logic              fill_go_q;       // decided last cycle: the first read
    logic              fill_active_q;   // fill cycles after the first read
    logic [IDX_W-1:0]  fill_cnt_q;
    logic [SLOT_W-1:0] fill_slot_q;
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
    assign str_queued    = aq_head_valid_q;
    assign str_cmd       = aq_head_valid_q ? aq_cmd       : seq_cmd_q;
    assign str_w_slot    = aq_head_valid_q ? aq_slot      : w_alloc_q;
    // The pair slot addresses both stores; the port stays distinct because the
    // two read ports are independently addressed by the sequencer.
    assign str_a_slot    = str_w_slot;
    assign str_uses_slot = aq_head_valid_q ? aq_uses_slot : is_tmma;
    assign str_ready     = !str_uses_slot || slot_ready_q[str_w_slot];

    logic [ENTRY_W-1:0] aq_push_data;
    assign aq_push_data = {is_tmma, w_alloc_q, seq_cmd_q};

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
        .stall       (stall[TS_STALL_CTRL])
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
    assign fill_idx      = fill_go_q ? '0 : fill_cnt_q;
    assign fill_last     = fill_run && (fill_idx == IDX_LAST);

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
    // BURST_BEATS aligned bank-row reads on consecutive cycles from the take:
    // beat 0's address is the admitted head's own base (the take cycle is the
    // only cycle it is legal to read), and beats 1..BURST_BEATS-1 walk one bank
    // row per cycle off the registered row base. A second burst can never
    // overlap one in progress — moves are strictly ordered and a TMEMLD commits
    // only at its order bound, which is this burst's chain point at the
    // earliest.
    logic burst_fire;
    assign burst_fire = str_take_fire && str_valid &&
                        (str_cmd.op == tensor_pkg::TENSOR_OP_TMEMLD);

    logic                burst_run_q;   // beats 1..BURST_BEATS-1
    logic [BCNT_W-1:0]   burst_idx_q;   // which beat burst_run_q presents
    logic [ROWSEL_W-1:0] burst_row_base_q;

    logic [BCNT_W-1:0] burst_beat;
    assign burst_beat = burst_run_q ? burst_idx_q : '0;

    logic burst_read;
    logic burst_last_read;
    assign burst_read      = burst_fire || burst_run_q;
    assign burst_last_read = burst_run_q ? (burst_idx_q == BCNT_LAST)
                                         : (burst_fire && (BURST_BEATS == 1));

    logic [ROWSEL_W-1:0] burst_row_sel;
    logic [ADDR_W-1:0]   burst_addr;
    assign burst_row_sel = burst_row_base_q
                         + {{(ROWSEL_W-BCNT_W){1'b0}}, burst_idx_q};
    assign burst_addr    = {burst_row_sel, {ROW_SH{1'b0}}};

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            burst_run_q <= 1'b0;
            burst_idx_q <= '0;
        end else if (tick_en) begin
            if (burst_fire) begin
                burst_run_q <= (BURST_BEATS > 1);
                burst_idx_q <= BCNT_ONE;
            end else if (burst_run_q) begin
                burst_idx_q <= burst_idx_q + BCNT_ONE;
                if (burst_idx_q == BCNT_LAST) begin
                    burst_run_q <= 1'b0;
                end
            end
        end
    end

    // no-reset: the row base is only consumed while burst_run_q (reset) is set,
    // and the take that sets it loads it in the same cycle.
    always_ff @(posedge clk) begin
        if (tick_en && burst_fire) begin
            burst_row_base_q <= str_cmd.a_base[ADDR_W-1:ROW_SH];
        end
    end

    // A fill and a burst are structurally exclusive (see the header), so no
    // arbitration exists here — only a mux.
    assign smem_rd_en   = tick_en && (fill_run || burst_read);
    assign smem_rd_addr = fill_run     ? fill_addr
                        : burst_run_q  ? burst_addr
                                       : str_cmd.a_base;

    // ---- TMEMLD assembly register ------------------------------------------
    // The row addressed on cycle k is on smem_rd_data_q during k+1, so every
    // beat but the last is captured here one cycle behind its own read. The
    // LAST beat is deliberately not captured: the cluster's overwrite mux
    // fronts this register and takes that beat live off the bus on the
    // burst_data_valid_q cycle, which is what keeps the move's write on the
    // spec's S+B+1 instead of a cycle behind it.
    //
    // Each held beat gets its own write enable rather than one variable
    // part-select write: the slot set is a compile-time constant of the burst
    // length, and an indexed write would name slots the register does not have
    // whenever HOLD_BEATS is not a power of two.
    genvar gb;
    generate
    if (HOLD_BEATS > 0) begin : g_burst_hold
        logic              burst_hold_en_q;   // a non-final beat is on the bus
        logic [BCNT_W-1:0] burst_hold_idx_q;  // which beat that is

        logic burst_read_early;
        assign burst_read_early = burst_read && !burst_last_read;

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                burst_hold_en_q <= 1'b0;
            end else if (tick_en) begin
                burst_hold_en_q <= burst_read_early;
            end
        end

        // no-reset: the beat index is only consumed while burst_hold_en_q
        // (reset) is set, and the read that raises it loads the index in the
        // same cycle.
        always_ff @(posedge clk) begin
            if (tick_en && burst_read_early) begin
                burst_hold_idx_q <= burst_beat;
            end
        end

        // no-reset: a held beat is only read on the burst_data_valid_q cycle,
        // which only the burst that wrote it can raise.
        for (gb = 0; gb < HOLD_BEATS; gb++) begin : g_beat
            localparam int                BI   = gb;
            localparam logic [BCNT_W-1:0] BIDX = BI[BCNT_W-1:0];
            always_ff @(posedge clk) begin
                if (tick_en && burst_hold_en_q &&
                    (burst_hold_idx_q == BIDX)) begin
                    burst_hold_q[gb*FILL_W +: FILL_W] <= smem_rd_data_q;
                end
            end
        end
    end else begin : g_burst_hold_none
        // A single-read burst holds nothing; the port is a tie-off the
        // cluster's mux never selects.
        assign burst_hold_q = '0;
    end
    endgenerate

    // ---- ownership request / grant (spec §5.7) -----------------------------
    // (a) a TMEMLD that is next to start, through and including its FIRST burst
    //     cycle; (b) the remaining beats of a burst already running; (c) a fill
    //     staged or in progress; (d) a fill that could be decided this cycle
    //     but for the grant.
    logic                   nxt_valid;
    tensor_pkg::tensor_op_e nxt_op;
    assign nxt_valid = aq_head_valid_q || seq_valid_q;
    assign nxt_op    = aq_head_valid_q ? aq_cmd.op : seq_cmd_q.op;

    // Clause (a) is qualified by start_gap so that "next to start" means the
    // sequencer's START cursor, not this unit's admit head — the two differ by
    // the commit lead (see the START CURSOR note in the header). Clauses (c)
    // and (d) read fill state, which has no lead, and are unqualified. Clause
    // (c) reads fill_run rather than fill_active_q so that it covers the staged
    // cycle — the fill's first read — which clause (d) no longer reaches.
    // Clause (b) is what carries the request past the take: the admitted head
    // advances on the take cycle, so from the burst's SECOND beat clause (a)
    // no longer names the TMEMLD and the running burst has to speak for itself.
    logic needs_smem;
    assign needs_smem = (nxt_valid && !start_gap &&
                         (nxt_op == tensor_pkg::TENSOR_OP_TMEMLD))
                     || burst_run_q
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
                fill_active_q <= (IDX_LAST != '0);
                fill_cnt_q    <= IDX_ONE;
            end else if (fill_active_q) begin
                fill_cnt_q <= fill_cnt_q + IDX_ONE;
                if (fill_last) begin
                    fill_active_q <= 1'b0;
                end
            end
            // At most one TMEMLD is ever outstanding here: admitting one blocks
            // every subsequent admit until its burst's LAST read is presented.
            // Clearing on that last read — not on the take — is what keeps a
            // fill from overlapping any beat of the burst: the next fill is
            // first decidable the cycle after it (spec §4.6.1).
            //
            // The set arm keys on admit_fire, NOT on the admit queue's push:
            // a TMEMLD admitted into an empty queue rides the head bypass and
            // is taken the same cycle, which suppresses aq_push while still
            // owing the whole burst. Keying on the push would leave the block
            // unarmed for exactly that op and let the fill behind it decide on
            // the burst's last-read cycle.
            //
            // The clear takes priority so a burst that is one read long — a
            // geometry whose bank row already carries a whole TMEM row —
            // presents its only read on the take cycle and arms nothing: set
            // and clear coincide there, and the block must end at S + 1. No
            // other coincidence exists, because a second TMEMLD cannot be
            // admitted while the block is up.
            if (burst_last_read) begin
                tmemld_pending_q <= 1'b0;
            end else if (admit_fire && is_tmemld) begin
                tmemld_pending_q <= 1'b1;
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
            fill_slot_q   <= w_alloc_q;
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
    // so each drives one mux. The write enables read the same copies for the
    // group remap, one copy per logical group position. There is no other
    // copy: the key has no consumer on the read side at all.
    (* altera_attribute = "-name DONT_MERGE_REGISTER ON", dont_touch = "yes" *)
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
            fill_wr_slot_q <= fill_slot_q;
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
    // This is only possible because swz(r) = (r & 8) | ((r & 7) ^ T) ACTS
    // SEPARATELY ON THE TWO HALVES OF THE ROW INDEX at the CH_PER_FILL
    // boundary: writing a logical row as (g, k) — group g = r / CH_PER_FILL,
    // position k = r % CH_PER_FILL —
    //
    //     g sits in physical bank row  g ^ key[SWZ_W-1:SUB_W]
    //     k sits at sub-chunk          k ^ key[SUB_W-1:0]
    //
    // so one physical bank row still carries exactly one aligned group of
    // CH_PER_FILL logical rows, internally permuted and never spilling into
    // another group. The normalization is therefore a key-controlled
    // permutation WITHIN the landing row — no cross-row movement, no second
    // write port, no change to the fill's address walk — and the GROUP REMAP
    // is spent entirely on the write enables below.
    //
    // The within-row permutation is an involution, so one XOR-indexed select
    // does it. Each output chunk indexes its OWN copy of the key (see the
    // capture block) so the select fanout is one mux per register.
    logic [CHUNK_W-1:0] xbar_chunk [CH_PER_FILL];
    genvar gx;
    generate
    for (gx = 0; gx < CH_PER_FILL; gx++) begin : g_xbar
        localparam int               XI   = gx;
        localparam logic [SUB_W-1:0] XIDX = XI[SUB_W-1:0];
        assign xbar_chunk[gx] =
            fill_chunk[XIDX ^ fill_wr_key_x_q[gx][SUB_W-1:0]];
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

            // The landing bank row fill_wr_half_q carries logical group
            // fill_wr_half_q ^ key[SWZ_W-1:SUB_W] (the group remap above), so
            // the compare is against the REMAPPED group. The key slice is
            // narrower than the group index by exactly the bit the swizzle
            // preserves, hence the zero extension; it is read from the copy
            // this chunk's data already indexes, which spreads the comparators
            // across the replicas instead of stacking them on one.
            logic [HALF_W-1:0] wr_group;
            assign wr_group = fill_wr_half_q
                            ^ {{(HALF_W-GRP_W){1'b0}},
                               fill_wr_key_x_q[CSUB][SWZ_W-1:SUB_W]};

            logic w_wr_en;
            logic a_wr_en;
            assign w_wr_en = fill_wr_valid_q && !fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (wr_group == CHALF_V);
            assign a_wr_en = fill_wr_valid_q &&  fill_wr_is_a_q
                          && (fill_wr_slot_q == SIDX)
                          && (wr_group == CHALF_V);

            // gc is the LOGICAL row: CHALF is its group — matched against the
            // landing row's remapped group above — and CSUB its position
            // within that group, taken off the normalizing crossbar.
            //
            // no-reset: a tile row is only read out of a slot whose fill has
            // written it, which slot_ready_q (reset) gates.
            // Each store rides its OWN freeze replica (the header's map): the
            // whole point of the split is that no single driver carries the
            // buffer's clock-enable load, so a row must take the replica of
            // the store it belongs to and never the control one.
            always_ff @(posedge clk) begin
                if (tick_en_w[gs] && w_wr_en) begin
                    wbuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
            always_ff @(posedge clk) begin
                if (tick_en_a[gs] && a_wr_en) begin
                    abuf_q[gs][gc] <= xbar_chunk[CSUB];
                end
            end
        end
    end
    endgenerate

    // ---- slot lifetime and allocation --------------------------------------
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
            end
            // The last fill read retires this cycle, so the operands are
            // resident from the next one.
            if (fill_last) begin
                slot_ready_q[fill_slot_q] <= 1'b1;
            end
            if (str_take_fire && str_uses_slot) begin
                slot_streaming_q[str_w_slot] <= 1'b1;
                stream_cnt_q[str_w_slot]     <= STRM_LAST;
            end
        end
    end

    // str_ready THREE cycles early: from LEAD_IDX onward the fill makes its slot
    // resident within RD_LEAD cycles. The three-cycle read-out obliges the
    // stream sequencer to drive the weight index three cycles ahead of the array
    // beat, so this — not str_ready — is what its start decision leads on. The
    // index is a compile-time constant of the fixed fill length, clamped at 0 so
    // a fill shorter than the lead would be announced from its very first read
    // and never from the decide cycle.
    assign str_ready_next3 = str_ready
                          || (str_uses_slot && fill_run &&
                              (fill_slot_q == str_w_slot) &&
                              (fill_idx >= LEAD_IDX));

    // ---- read-out window guard (elaboration time) --------------------------
    // The read-out has NO read-during-write forwarding path, and this block is
    // what makes that safe to rely on: it re-derives the window arithmetic from
    // the elaborated parameters and fails the build if any operand beat would
    // be muxed on a cycle its row is still on the SMEM return bus.
    //
    // Measuring everything from a fill's DECIDE cycle F: read g is presented at
    // F+1+g, its row is on smem_rd_data_q during F+2+g, and it is in the flop
    // array from F+3+g (GRD_FLOP_LAG). The earliest start is
    // S = F + 1 + LEAD_IDX + RD_LEAD, weight beat r muxes at S+r-1 and
    // activation beat i at S+i, and logical group h of a tile is first muxed by
    // its lowest row, r = h*CH_PER_FILL. A group's margin therefore grows by
    // CH_PER_FILL-1 per h, so h = 0 is the worst case in both phases and two
    // scalar checks cover the whole table.
    //
    // The one term that is not a fill-walk offset is GRD_SWZ: the §2.2 group
    // remap puts logical group h on the fill read carrying physical bank row
    // h ^ key[SWZ_W-1:SUB_W], which for h = 0 is up to 2^GRP_W - 1 reads LATER
    // than the walk's own index. The guard takes that worst case, so it holds
    // for every operand base rather than for the unpermuted one.
    //
    //   B g0   read at F+1+GRD_SWZ, muxed at S-1
    //                                      margin S - 1 - GRD_FLOP_LAG
    //                                             - GRD_SWZ
    //   A g0   read at F+1+FETCH_PER_TILE+GRD_SWZ, muxed at S
    //                                      margin S - (GRD_FLOP_LAG +
    //                                                  FETCH_PER_TILE +
    //                                                  GRD_SWZ)
    //
    // A negative minimum means some beat needs the bypass. Both are >= 0 at the
    // shipped geometry and the A group-0 margin is 1 — thin enough that this is
    // a guard and not a comment. Note it is the fill LENGTH that carries the
    // margin: with the lookahead clamp inactive, S = F + FILL_READS + 1 and the
    // A group-0 margin reduces to FETCH_PER_TILE - 2 - GRD_SWZ.
    localparam int GRD_FLOP_LAG = 3;
    localparam int GRD_S        = 1 + LEAD_IDX_I + RD_LEAD;
    localparam int GRD_SWZ      = (1 << GRP_W) - 1;

    localparam int GRD_M_B     = GRD_S - 1 - GRD_FLOP_LAG - GRD_SWZ;
    localparam int GRD_M_A     = GRD_S - (GRD_FLOP_LAG + FETCH_PER_TILE
                                          + GRD_SWZ);

    localparam int GRD_MARGIN  = (GRD_M_B < GRD_M_A) ? GRD_M_B : GRD_M_A;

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
            // The burst's LAST bank row is on the return bus the cycle after
            // its read; every earlier beat is already in the assembly register
            // by then, so this one pulse marks the cycle the whole TMEM row
            // exists.
            burst_data_valid_q <= burst_last_read;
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
