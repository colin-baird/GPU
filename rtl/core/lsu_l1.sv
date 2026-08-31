// lsu_l1 — the L1 data cache CONTROLLER (spec §5.2.1, §5.3, §5.3.1, §5.3.2,
// §5.3.3, §5.3.4, §5.4, §5.6.1). This is the unit that turns the six §5.3
// flows into cycles: read hit, read miss (primary and secondary), write hit,
// written-around write miss, chained write miss, fill install and its drain
// replay, chain drain, pinning, and the FILL > drain > HIT arbitration of the
// shared lane<->line port.
//
// It owns NO storage and NO datapath width. Every array, file, ledger and
// queue in the L1 is a sibling unit; what lives here is the SEQUENCING and the
// narrow steering between them:
//
//   l1_tag_array   residency          (lookup C -> verdict C+2, install)
//   l1_pin_file    the chain pin      (two query ports, same C+2 schedule)
//   l1_mshr        the miss file      (allocate / release / entry read /
//                                      drain candidate / fill receipt / the
//                                      external read-request slot)
//   l1_data_array  the lane<->line port and the line data (GATHER / SCATTER /
//                                      FILL, one command port, N beats)
//   l1_fill_skid   the fill beats in flight
//   lsu_mem_cluster the external-memory transport (read slot, write slot +
//                                      WRITE_BUFFER_FULL, response metadata,
//                                      fill beats)
//
// Sim mirror: `L1Cache` (sim/src/timing/cache.cpp) — `process_load`,
// `process_store`, `handle_responses` / `complete_fill`,
// `drain_secondary_chain_head`, and the tick-order that realizes the sim's
// FILL > secondary drain > HIT priority. The sim resolves all of it inside one
// tick against `tags_.current()`; here every one of those reads is a pipelined
// sub-unit with a published schedule, and the DIVERGENCES that follow are
// enumerated below rather than absorbed.
//
// ---------------------------------------------------------------------
// THE ONE STRUCTURAL RULE: EVERY PRESENTED VALUE IS A REGISTERED VALUE
//
// Every sub-unit input this controller drives is either (a) one of this
// module's own flops, (b) a sibling sub-unit's `*_q` output, or (c) a pure
// slice of the CLIENT COMMAND SLOT, which is the coalescer's flop output
// arriving as an input port (§5.3.3's registered forward edge). The only
// combinational logic between a flop and a sub-unit pin is VALID QUALIFICATION
// and PRIORITY SELECTION, both computed from flops alone.
//
// That is what keeps this module free of the loop each sibling's header warns
// about: no presented value is ever a function of a backward wire the same
// sub-unit drives on the same cycle. Concretely — `mshr_alloc_valid` never
// reads anything the MSHR derives from it (`alloc_full` is a function of the
// file's valid vector alone), and `tg_cmd_*` never reads `tg_cmd_stall` except
// in the direction that is legal, the controller's own accept term.
//
// THE ARRAY COMMAND PORT GETS MORE THAN THAT: A RANK OF ITS OWN.
// `l1_data_array`'s pins are driven from `ar_*_q`, this module's own flops,
// with NOTHING combinational from the client slot, the MSHR's interrogation
// outputs or the fill FSM reaching them. That is not a style preference — it
// is the boundary every P18 measurement was taken at. Without the rank the
// pass-through stacks three modules' cones into one period: the client slot
// feeds the MSHR's same-line comparator bank, which feeds this module's
// arbitration and row steering, which feeds the array's `cmd_port_conflict`
// and grant, which feeds the array's own 1,322-fan-out operand-record enable
// tree — eight logic levels, measured at 10.8 ns by P23 round 1. The rank cuts
// it in two: the arbitration and the operand mux terminate in the rank's flops,
// and the array sees a registered command exactly as its own contract asks.
//
// WHAT CROSSES THE RANK, IN ONE DIRECTION EACH:
//
//   act / fill FSM / drain candidate  --(priority select, flop-only)-->  RANK
//   RANK  --(flop outputs)-->  l1_data_array's command pins
//   l1_data_array.cmd_stall  --(combinational backward)-->  the RANK'S HOLD
//
// The backward edge lands on the rank's LOAD ENABLE and on nothing else: a
// refused presentation holds the rank unchanged and re-presents next cycle, and
// the rank is reloadable on any cycle it is empty OR is being granted, so a
// stream of operations still turns over at the port's own cadence.
//
// THE PRIORITY RESOLVES ONE CYCLE EARLIER, ON FLOP-ONLY TERMS. FILL > PDRAIN >
// SDRAIN > HIT is evaluated at the LOAD point now, and every one of the four
// request terms is a function of registers alone: `req_fill` off the fill FSM
// and the pin verdict, `req_pdrain` off the FSM and the entry-read rank,
// `req_sdrain` off the MSHR's registered candidate, and `req_hit` off the act
// rank — including its store fork, which rides `act_merge_q` (registered at the
// verdict) rather than the MSHR's live comparator bank. The only backward term
// in the load enable is the array's `cmd_stall`, and it gates the enable rather
// than steering the data.
//
// ---------------------------------------------------------------------
// THE CLIENT FACE IS MEMORYLESS, AND THE SLOT IS THE ONLY COPY (§5.3.3)
//
// §5.3.3: "the cache is a memoryless command consumer — it attempts the staged
// command and clears the slot regardless of outcome; producer-side retry lives
// entirely in the coalescing unit". Here that is literal: THIS MODULE HOLDS NO
// COMMAND IT MIGHT STILL HAVE TO RE-DECIDE. The wide fields (32 byte offsets,
// the lane mask) are read straight out of the producer's slot
// on the cycles they are needed — the tag lookup at N, the MSHR's
// `alloc_meta_q` at the allocate cycle, the ARRAY COMMAND RANK's load — and
// `cmd_stall` (COMBINATIONAL backward) holds the slot's FIELDS stable for the
// length of the attempt. `cmd_valid_q` is the one pin with a different clock:
// the producer drops it the cycle after acceptance (it reads `!cmd_stall`
// combinationally at the presentation cycle), because a registered producer
// that held valid into the outcome cycle would be re-accepted — `busy_q` and
// `cmd_done_q` change on the same edge, so on the outcome cycle the stall is
// already low while the producer's pins were fixed one edge earlier. Every
// post-acceptance read in this module takes the FIELDS, never valid, so the
// early fall is invisible here. What the controller keeps is the NARROW
// verdict rank, four bits
// describing an attempt in flight, and — once the disposition is final — one
// DECIDED operation in the array command rank on its way to the port. The rank
// is not a command buffer: it is the registered command slot the array's own
// contract requires, and there is no path by which its contents are
// reconsidered, re-arbitrated or replayed.
//
// The attempt's outcome cannot be known at C — the tag verdict is at C+2 and
// the port grant later still — so the outcome travels back as a REGISTERED
// forward response, `cmd_done_q` / `cmd_retry_q` / `cmd_reason_q`. A `retry`
// means the producer must re-present the same command; there are exactly two
// causes and both need a FRESH tag verdict, which is why they cannot be
// resolved by waiting:
//
//   LINE_PINNED  — the miss would install into a set holding a pinned OTHER
//                  line (§5.3.1). The gate covers a load miss (primary and
//                  secondary alike, as the sim's does) and a CHAINING store
//                  miss; a written-around store miss reaches neither this gate
//                  nor MSHR_FULL (§5.3.1, last sentence of *Allocation*).
//   TAG_STALE    — a fill installed into this command's set while the attempt
//                  was in flight, so the latched verdict describes a tag that
//                  no longer exists. This is §5.3's fill/lookup retry widened
//                  from one cycle to the attempt's whole window: the tag
//                  array's own `cmd_stall` refuses a command PRESENTED on an
//                  install cycle, and this term refuses one that was presented
//                  earlier and is still resolving. Its partner is the SAME-ROW
//                  FILL INTERLOCK, which keeps an attempt out of the array
//                  command rank while an install into its row is pending — the
//                  array's turnaround rule would otherwise release the attempt
//                  onto the port at exactly the cycle the eviction lands, one
//                  cycle before `stale_q` could bounce it. The two terms are
//                  contiguous by construction, so no cycle of the install's
//                  window is uncovered.
//
// Everything else — PORT_BUSY, MSHR_FULL, WRITE_BUFFER_FULL — is a resource
// the controller can re-test every cycle with the verdict it already has, so
// the attempt WAITS in place rather than bouncing. Observationally the
// producer cannot tell the two apart (it is held by `cmd_stall` either way);
// waiting is strictly cheaper, because a bounce costs a fresh three-cycle
// lookup. `st_stall_q` publishes which resource is being waited on, one bit
// per §5.3 stall reason, for the counters those reasons name.
//
// ---------------------------------------------------------------------
// THE PAYLOAD DOES NOT CROSS THE RANK (§5.3.3, §5.3.1)
//
// A store's 32 lane words are the widest thing the §5.3 flows move, and this
// module holds none of them. Every consumer takes them EIGHT LANES AT A TIME —
// the array's select stage reads the operand record one phase group per beat in
// ascending order, with at least one beat per phase and no early exit (§5.3's
// normative walk) — so the payload travels as a BEAT BUS whose schedule is fixed
// relative to the array grant, and the array command rank keeps offsets, mask,
// row, tag and controls but no payload half at all.
//
//   IN from the client, on `cmd_wbeat_q`: beat 0 stands with the presented
//   command, and `cmd_dtake` (this module's backward pulse, at the store's array
//   grant or at its chained-miss allocate) starts the producer's walk, so beat p
//   stands during dtake+p.
//   THROUGH to the array, on `ar_payload_beat_q`: a 2:1 between that pin and the
//   MSHR's payload column read, on the array's own grant-relative schedule —
//   beat p during grant+p, which is exactly one row per cycle into the operand
//   record and exactly one cycle ahead of the select stage that reads it.
//   ASIDE into the MSHR, for a chained store secondary: the same four beats
//   registered onto a narrow column write face over the four cycles after the
//   allocate, replayed out of those columns at that entry's own drain.
//
// The body's THE PAYLOAD IS A BEAT BUS carries the capture rules; §5.3.1's
// entry record splits along the same seam, into a control column and four
// payload columns.
//
// ---------------------------------------------------------------------
// THE LOOKUP PIPELINE, AND WHY ONE COMMAND IS IN FLIGHT
//
// Writing C for the cycle the client slot is presented and accepted (N is
// reserved throughout this file for §5.3's phased beat count — the lane<->line
// port's occupancy, which is a property of the lanes and not of the schedule):
//
//   C     LOOKUP. `tg_cmd_*` and the pin file's MISS query are presented, both
//         from the slot. `busy_q` sets.
//   C+1   (in flight — the tag array is comparing.)
//   C+2   VERDICT. `tg_lu_*` and `lu_pinned_q` publish together, by
//         construction: `l1_pin_file`'s query ports were built to land on
//         `l1_tag_array`'s schedule precisely so the LINE_PINNED conjunction
//         ("valid AND different tag AND pinned") meets on ONE cycle. The MSHR's
//         same-line answer (`ms_alloc_merge`) is read on this cycle too — the
//         disposition takes it and the tag verdict TOGETHER, see RESIDENCY IS
//         NOT THE HIT CONDITION below — and the whole disposition is REGISTERED
//         into the act rank.
//   C+3.. ACT. The disposition drives one of: an MSHR allocate (which retires
//         the attempt on the spot), a bounce, or a request for the ARRAY
//         COMMAND RANK. Re-evaluated every cycle until its resource is won.
//   C+4.. PRESENTATION. A rank loaded at C+3 stands on the array's pins at
//         C+4 and is granted there if the array accepts; a refused
//         presentation holds and re-presents.
//
// ONE COMMAND AT A TIME. `cmd_stall = busy_q || tg_cmd_stall`, so the next
// command is not presented until this one resolves. The reason is the slot:
// the rank's load reads the producer's wide fields, and a bounce can still
// happen after that load is committed, so the slot must stay presentable
// until the array grant retires it (see MEMORYLESS above). The cost is a
// client acceptance cadence of 6 cycles for a port-consuming command against
// the port's own 4-cycle regrant — one of the registered divergences below.
//
// ---------------------------------------------------------------------
// RESIDENCY IS NOT THE HIT CONDITION (§5.4 *Guaranteed*)
//
// §5.4: same-line MSHR merging "serializes accesses to one cache line behind
// the fill in flight for it: a load miss allocates the primary and fetches, and
// every later same-line access — load or store — chains behind it as a
// secondary and drains against the installed line in allocation order ... This
// holds whether the load finds the line already resident, finds a tag becoming
// valid during a fill, or arrives during an in-flight miss."
//
// THE TAG ANSWERS HIT BEFORE THE CHAIN IS DONE. The install completes and the
// tag flips at B+12, but the members that install was fetched FOR drain
// afterwards, one per port period. Between those two moments the line is
// resident and the chain is live at the same time, and an access served on
// residency alone would jump the queue — a younger load reading the line before
// an older store secondary composed into it, or a younger store's record
// reaching memory before an older secondary's. So the disposition is a
// conjunction of two answers, both read at the verdict cycle:
//
//   SERVED DIRECTLY   the tag HITS and `ms_alloc_merge` is low — resident, and
//                     no same-line entry still un-drained.
//   CHAINS            anything else. A miss chains or writes around exactly as
//                     before; a RESIDENT access with a live chain allocates a
//                     SECONDARY on that chain and drains against the installed
//                     line at its turn, which is the same secondary machinery,
//                     the same drain, and the same record path.
//
// NOTHING DOWNSTREAM CHANGES, AND THAT IS THE POINT. A resident secondary is
// not a new flow: the allocate is the one the store fork already used, the
// drain replays out of the same metadata columns, the pin already protects the
// line (the chain it joins is the chain whose install made the line resident,
// so the pin has been set since that install's grant), and §5.3's drain screen
// still cannot fail. The three things that ARE new are stated where they live:
// the disposition's conjunction (the verdict block), the allocate's hold on a
// chain-closing pin clear, and the bounce when the chain drains out from under
// a latched chaining disposition (both at the allocate).
//
// MSHR PRESSURE IS BOUNDED AND CANNOT WEDGE. A run of same-line accesses over a
// live chain consumes one entry each, so a chain is bounded by NUM_MSHRS and
// the (NUM_MSHRS+1)-th access waits on `MSHR_FULL` exactly as a miss does. That
// wait always ends: a waiting attempt holds no entry, no rank slot and no
// record slot, and the chain's drains need only the pinned line and the port,
// neither of which the waiting attempt can take.
//
// ---------------------------------------------------------------------
// THE FILL SEQUENCE (§5.3.1's RTL note, §5.3.3's deferral, §5.3.4's receipt)
//
// One fill at a time, driven by a five-state FSM. Writing B for the cycle the
// line's LAST beat is accepted on the bus (the accounting `l1_fill_skid`'s
// entry uses), and G for the install's grant:
//
//   F_IDLE    The skid head is a line's FIRST beat (`head_beat_q == 0`) — the
//             earliest moment the line is identifiable, which at four beats is
//             cycle B, three cycles before the receipt. `erd_req` is presented
//             for `head_idx_q` and the index is captured.
//   F_DESC    B+1. `erd_line_addr_q` is the line's address; the set and tag it
//             splits into are captured (26 flops, the only fill state that is
//             not one bit).
//   F_PIN     B+2 onward. The FILL-DEFER query (§5.3.3) is presented every
//             cycle; its verdict lands two cycles later, at B+4, on the same
//             schedule as a tag verdict. A pinned set PARKS the fill at the
//             skid head — §5.3.4's accepted head-of-line coupling — and the
//             query re-runs until the pin clears. The receipt
//             (`fill_ready_q[idx]`, set at B+3) is ANDed in here, so the grant
//             cannot outrun the beats: the install pops one beat per compose
//             cycle and must not underrun.
//   (rank)    B+4 — the install wins the rank's load the cycle its verdict
//             lands. The FSM advances on the LOAD, not the grant: a
//             presentation in the rank is committed and must not be
//             re-requested.
//   (grant)   B+5 — the presentation is granted the following cycle. The CHAIN
//             PIN is set one cycle after that, off the registered grant, which
//             is still far ahead of any competing fill's decision (the FSM
//             installs one line at a time).
//   F_INSTALL The array writes the four quarters at G+3..G+6 = B+8..B+11 and
//             publishes its completion pulse at G+BEATS+3 = B+12 — the install
//             is a fixed four beats (identity presence), so these are exact. `erd_req` is
//             re-presented EVERY cycle here, which is what keeps `erd_meta_q`
//             live for the drain replay without ever copying 1,299 bits into
//             this module.
//   (complete) B+12. The TAG INSTALL is presented on this cycle and not
//             before: §5.3's install-before-drain rule — the tag flips to HIT
//             only after the install completes, so a partially installed line
//             is never gatherable. The primary's GATHER replay wins the rank
//             on this same cycle and is granted at B+13 — ONE CYCLE INSIDE the
//             array's any-writer window rather than exactly on its edge, since
//             that window opens at the INSTALL's G+BEATS+3 = B+12. The rank's cycle
//             therefore lands entirely inside existing slack here: the
//             install-before-drain ordering gains a cycle of margin rather
//             than losing one.
//   F_PDRAIN  Only reached if that load was refused; it re-requests.
//
// WHY THE PIN IS SET AT THE GRANT AND NOT AT THE INSTALL'S COMPLETION.
// §5.3.1 makes the pin load-bearing for DATA CORRECTNESS: between an install
// and the drain that reads it, a competing fill for another line in the same
// set could evict the only copy of the fetched data. Two things close that
// window here, and the pin is the second: the FSM installs ONE line at a time,
// so no competing fill can even be requested until this one's drain is
// granted, and the pin is committed long before that. A client MISS that
// queried the pin before the grant is covered independently — its allocation
// is harmless, and the install it eventually earns runs this same F_PIN
// deferral.
//
// ---------------------------------------------------------------------
// THE DRAINS, AND WHY AN ENTRY IS RELEASED AT ITS DRAIN'S GRANT
//
// §5.3.1 (RTL note): every entry — the primary included — is released at ITS
// OWN DRAIN, because its metadata is what the drain replays with. The metadata
// is consumed by the array AT THE GRANT (the operand record is latched there),
// so the release is presented one cycle after the grant rather than after the
// whole beat run. That is a controller-owned choice with a measurable
// consequence, so it is stated rather than buried: it makes a chain drain at
// ONE MEMBER PER ITS OWN N CYCLES, matching the timing model's cadence, where
// releasing at completion would cost a further N+1 cycles per member.
//
// It is safe for a LOAD drain because a GATHER's array read happens at its
// grant edge and nothing it still needs from the entry survives past the grant.
// IT IS EQUALLY SAFE FOR A STORE DRAIN, whose store words are not in the rank
// at all — they stream out of the MSHR's payload columns over grant..grant+3
// (THE PAYLOAD DOES NOT CROSS THE RANK below), which outlives the release. The
// read cannot collide with a reallocation's write because THE PAYLOAD PLANE IS
// COLUMN-BANKED PER ENTRY and the two walks are offset: the replay reads column
// t-GRANT during cycle t, while any reallocation of that same index allocates at
// some cycle A and writes column t-A-1, so an equality would need A = GRANT-1 —
// an allocate into an entry still valid at its own drain's grant, which the file
// never offers. Even at the earliest possible release the write column strictly
// trails the read column. THE PIN CLEAR RIDES THE RELEASE on the same argument:
// the pin protects the LINE's residency for the drain's array access, which is
// committed at the grant. Everything either path needs — the index, the chain's
// last-member bit and the line address — is captured into the rank at the LOAD,
// so nothing re-reads the file.
//
// THE CANDIDATE IS BLOCKED FOR THREE CYCLES after the rank takes it, because
// `l1_mshr` keeps offering an entry until its release is visible and the
// registered array command lets the rank free and reload in consecutive
// cycles. The three terms and the cycle each covers are at the block itself
// (search THE CANDIDATE MUST BE BLOCKED FOR THREE CYCLES).
//
// THE DRAIN SCREEN IS NOT RE-APPLIED. The sim screens a candidate against the
// tag array (resident, matching, pinned) and moves to the next on a failure.
// `l1_mshr`'s header proves that screen cannot fail for a chain head — a
// secondary heads its chain only after its predecessor's drain, and the chain
// pin has held the line resident since the install — so re-deriving it here
// would spend a three-cycle tag lookup per drain to confirm an invariant. The
// invariant is relied on instead; it is an SVA obligation at settle.
//
// ---------------------------------------------------------------------
// THE PIN SET AND CLEAR CANNOT COLLIDE, AND THE PORT IS WHY
//
// `l1_pin_file`'s input contract forbids a set and a clear naming the same set
// on one cycle, and here they cannot be presented on the same cycle at all —
// the argument is at the ledger commands themselves (search THE PIN LEDGER
// COMMANDS).
//
// THE CHAIN-GROWTH SUPPRESSION. A pin is cleared by the LAST member of its
// chain, and "last" is read from state up to two cycles old, so a secondary
// that joined the chain inside that window would be orphaned behind a cleared
// pin. The clear is therefore qualified by a chain-growth verdict computed as
// an INDEX EQUALITY against the entry being released — narrow enough to cover
// the grant cycle itself as well as the registered window. The three cycle
// groups it spans, and why firing is never over-broad, are argued at the
// verdict itself (search THE CHAIN-GROWTH VERDICT IS AN INDEX EQUALITY).
//
// ---------------------------------------------------------------------
// THE WRITE-THROUGH PATH (§5.3.2, and its RTL note)
//
// A write-through record is assembled from the ARRAY'S COMPOSE TAP and from
// nowhere else — no second port operation, no read-back of the line the store
// just composed. The tap publishes one {line data, byte enables} pair per
// SCATTER beat at G+4..G+N+3, and this module merges them in place, under their
// own byte enables, into ONE OF TWO RECORD SLOTS.
//
// TWO SLOTS, AND ONE OF THEM IS THE TRANSPORT'S. The HEAD slot IS the
// transport's registered write slot — `mem_wr_req_data_q` / `mem_wr_req_be_q` /
// `mem_wr_req_addr_q` are the accumulator, exactly as they were when there was
// only one — so a run that finds the face clear accumulates straight into it
// and is staged at G+N+4 with nothing between it and the bus. The SHADOW slot
// (`sh_data_q` / `sh_be_q` / `sh_addr_q`) takes the run whose face is still
// occupied by an older record, and is handed over WHOLESALE the first cycle the
// face clears. THE HAND-OFF IS A LOAD ENABLE, NOT A MULTIPLEXER: the head's
// flops take the shadow's flops on one enabled edge, so nothing combinational
// is ever inserted between a record and the transport's pins, and the write
// face's REGISTERED-forward contract is the same one `lsu_mem_cluster` was
// built against. `WRITE_BUFFER_FULL` is still the transport's combinational
// `wr_req_stall`, read the cycle the record would be staged — §5.3.2's RTL note
// verbatim, and not a second occupancy counter.
//
// THE RECORD IS MASKED FOR ALL THREE ARMS. §5.3.2's RTL note is what governs:
// the record is the tap's products, "whether or not the array write was
// suppressed". A store hit, a written-around store miss and a store-secondary
// drain therefore all send exactly the bytes their lanes named. That is
// correct under write-through for the two resident arms as well — every other
// byte of the line already equals memory — and it is what makes the store cost
// one lane<->line grant and no more.
//
// WHY TWO SLOTS AND NOT ONE. A record occupies its slot from its ATTEMPT'S RANK
// LOAD (the reservation cycle, below) to the transport's accept at G+N+4, which
// is N+5 cycles — longer than the client face's own acceptance cadence of 6.
// With one slot that occupancy IS the store's period: a second SCATTER could
// not be requested until the first record had been taken, so stores paced at
// N+6 while every other command paced at 6. With two, the store's period is the
// CLIENT FACE's, and the record path sustains one record per ceil((N+5)/2)
// cycles — 5 at the beat floor, below the face's 6 at every N in [4, 16], so it
// is never the binding term for a client store. The one place it still binds is
// a chain of STORE secondaries, which is drain-paced rather than face-paced:
// at the floor those drain one member per 5 cycles instead of the port's 4.
//
// ONE ACCUMULATION AT A TIME, WHICH IS WHY THE MERGE STATE IS SINGULAR. Two
// SCATTER grants are at least the earlier operation's N cycles apart (the
// array's regrant rule), and a run's taps are G+4..G+N+3, so the successor's
// first tap is at G+N+4 at the earliest — one cycle past its predecessor's
// last. Tap runs are therefore disjoint, and the first-beat detect, the beat
// pointer's absence, the run's captured line address and the target-slot latch
// are all single, whatever is queued behind them. The SLOTS are what double;
// the accumulator's control is not.
//
// THE ADMISSION GATE IS AN OCCUPANCY, AND IT IS TESTED AT THE RANK'S
// LOAD. The RECORD LEDGER (`wrec_v_q` / `wrec_line_q`) holds one line address
// per record reserved-but-not-yet-accepted, in order, and `wrec_pend_q` holds
// the one reservation that is younger than the ledger: a SCATTER's rank load
// sets the pending bit, the next edge pushes it into the ledger, the
// transport's accept pops it, and a SCATTER may not be REQUESTED while two
// reservations stand anywhere in that pair of structures. Reserving AT THE LOAD
// rather than at the grant is load-bearing for the same reason it always was —
// the two are different cycles, and a reservation taken at the grant would
// leave the cycle between open for a third SCATTER to enter the freed rank; the
// pending bit is what keeps the reservation cycle the LOAD cycle even though
// the ledger entry is one edge behind it. The occupancy is the whole gate
// (`wthru_free`), it is flops, and it never reads the transport's stall, so the
// rank's load cone is unchanged. The LINE ADDRESSES the same reservations carry
// are what close §5.4's read-behind-write blind spot — see THE RECORD LEDGER'S
// OTHER JOB at the ledger itself.
//
// A FREE SLOT AT EVERY RUN'S FIRST TAP, WHICH IS THE OBLIGATION THE GATE
// DISCHARGES. At most one OTHER record can exist when a run reaches its first
// tap: the run's own reservation took the ledger to two entries at its rank
// load, no further load is admitted then, and it only empties in between. One
// record occupies one slot, so a slot is always free — and the target rule
// picks it correctly, because the only state in which the shadow holds while
// the head is clear lasts exactly the one cycle before the hand-off fires, and
// a first tap landing on that cycle rides the hand-off out of the shadow on the
// same edge it writes beat 0 into it. Two full slots at a first tap is the
// unreachable state the gate excludes; it is an SVA obligation at settle.
//
// IN ORDER, AND TWO STORES TO ONE LINE ARE WHY IT MATTERS. Records reach the
// transport strictly in SCATTER-grant order: a run accumulates into the head
// only when NOTHING is pending anywhere (head clear and shadow empty), and the
// ORDER IS ALSO WHY THE LEDGER'S OLDEST ENTRY IS THE ONE IN THE HEAD SLOT, which
// is what lets the §5.4 read hold stop covering an entry the transport's screen
// has taken over. The
// only other path into the head is the shadow's hand-off, which waits for the
// head to drain. A younger record can therefore never overtake an older one,
// so two stores to the SAME LINE reach memory in grant order and §5.4's
// same-line store ordering survives the second slot untouched.
//
// A pleasant consequence: §5.3.2's single-enqueue-port arbitration among
// {store hit, store write-around, store-secondary drain} needs no logic here.
// Every enqueue is one SCATTER's tap run, only one tap run is ever accumulating,
// and the port grants one command per cycle — the three can never collide.
//
// ---------------------------------------------------------------------
// PORT ARBITRATION: FILL > DRAIN > HIT, AT THE RANK'S LOAD POINT
//
// One priority select per cycle over four requesters, feeding the ARRAY
// COMMAND RANK. It never preempts: a presentation already in the rank is
// committed and rides to its grant, and the arbitration only runs on cycles
// the rank can take a new one (`rank_free` = empty, or being granted). A
// requester that loses simply re-requests next cycle with the priority
// re-evaluated. The primary's drain replay sits at the TOP of the drain tier —
// it is the oldest member of its chain and nothing else on that chain can
// proceed until it is granted.
//
//   1. FILL        the install (§5.3.1 *Port model*)
//   2. PDRAIN      the primary's GATHER replay
//   3. SDRAIN      the secondary chain head (GATHER or SCATTER by is_store)
//   4. HIT         the client command
//
// MOVING THE ARBITRATION A CYCLE EARLIER DOES NOT WEAKEN §5.3.1's PRIORITY.
// The rule is about which operation the shared network serves next, and the
// rank is a one-deep in-order staging of exactly that decision: at most one
// operation is ever pending between the decision and the port, and it is the
// one the priority chose. What the rank forbids is re-deciding — a FILL that
// becomes ready while a HIT sits in the rank waits for the port rather than
// displacing it. That costs the fill at most the refused HIT's remaining
// wait, is bounded by the port's own cadence, and buys the property that
// nothing is ever loaded into the rank and then abandoned.
//
// ---------------------------------------------------------------------
// THE SIX TIMELINES. Three symbols: C = the client slot's presentation cycle,
// B = the cycle a fetched line's LAST beat is accepted on the bus, and N =
// THE OPERATION'S PHASED BEAT COUNT at the lane<->line port (§5.3:
// N = SUM_p max(1, quarters phase p touches), N in [4, 16], floor 4). N is a
// property of THAT operation's lanes, so a constant below that carries an N is
// EXACT whenever each of the operation's phases stays inside one quarter — the
// unit-stride and sparse cases, and every case any measured workload produces —
// and grows beat for beat with the quarter spread otherwise. THE FILL/INSTALL
// CONSTANTS ARE ALWAYS EXACT: a fill's presence is the identity, so its run is
// always exactly BEATS = 4 beats. These are the numbers every downstream
// consumer keys off — they are stated ONCE, here.
//
//   1. LOAD HIT              lookup C, verdict C+2, rank load C+3, array grant
//                            C+4, WRITEBACK PRESENTED C+N+7 (C+11 at the floor).
//                            "Hit" here is the DIRECT disposition — resident AND
//                            no live same-line chain (RESIDENCY IS NOT THE HIT
//                            CONDITION). A resident access with a live chain is
//                            timeline 3 or 6 instead, on its chain's schedule.
//   2. LOAD MISS (primary)   accepted C+3 (the allocate), read request stands
//                            C+4. Install: rank load B+4, GRANT B+5, array
//                            writes B+8..B+11, INSTALL COMPLETE B+12 (the tag
//                            installs here — all four exact, the install being
//                            a fixed four beats), primary GATHER rank-loaded
//                            B+12 and granted B+13, LANES WRITTEN B+N+16
//                            (B+20 at the floor).
//   3. LOAD SECONDARY        accepted C+3; drained at its chain turn, granted
//                            exactly its PREDECESSOR's N cycles after that
//                            predecessor's grant (B+17 for the first behind a
//                            primary granted at B+13 whose walk was the floor),
//                            LANES WRITTEN grant+N+3. Identical whether the
//                            lookup MISSED or found the line already resident
//                            with the chain still draining — the disposition
//                            differs, the schedule does not.
//   4. STORE HIT             rank load C+3, grant C+4, array updated by
//                            C+N+6, taps C+8..C+N+7, WRITE RECORD STAGED
//                            C+N+8 (C+10 / C+8..C+11 / C+12 at the floor) —
//                            or C+N+9 when the run took the SHADOW slot, the
//                            hand-off's one cycle, which is only reachable
//                            while an older record still holds the face.
//   5. WRITTEN-AROUND STORE  identical to 4, with the array write suppressed:
//                            the tap is the store's whole effect.
//   6. STORE SECONDARY       accepted C+3 (the secondary allocation), its four
//                            payload columns written C+4..C+7; drained as a
//                            SCATTER at its chain turn — granted its
//                            predecessor's N cycles after that predecessor's
//                            grant (5 cycles rather than 4 at the beat floor,
//                            the record path's own rate), payload columns
//                            replayed grant..grant+3, array updated by
//                            grant+N+2, record staged grant+N+4 (grant+N+5 via
//                            the shadow), entry released grant+1.
//
// Sustained rates: one client command per 6 cycles when it consumes the port at
// the floor (per 5 when it only allocates), one STORE at that same 6 — the two
// record slots sustain one record per ceil((N+5)/2) cycles, which is under the
// face's rate at every N, so the write path no longer sets the store's period —
// one chain member per ITS OWN N cycles (a STORE chain per 5 at the floor,
// where the record path's rate is above the port's), one fill install per line.
//
// ---------------------------------------------------------------------
// REGISTERED DIVERGENCES vs THE TIMING MODEL (the standing small-divergence
// policy — every one is stated, none absorbed)
//
//   D-A  LOAD HIT LATENCY. C -> C+N+7, where the model applies at C+N. Four
//        cycles are control: the tag array's registered verdict (2),
//        this module's registered disposition (1) and the ARRAY COMMAND RANK
//        (1). Three more are `l1_data_array`'s own registered +3. THE
//        DIVERGENCE IS THE SEVEN, NOT THE N: the walk itself is the model's.
//   D-B  CLIENT CADENCE. One command per 6 cycles for a port-consuming command
//        at the beat floor (the model consumes one per cycle; the port's own
//        ceiling is N). The attempt is retired at the array GRANT rather than at
//        the rank's load, because a bounce is still possible after the load
//        and only the client slot can be re-presented. Remedy if it matters: a
//        second client slot upstream, so a lookup can start while the previous
//        presentation waits.
//   D-C  MISS ACCEPTANCE. A miss resolves at C+3 (the allocate) and the read
//        request stands at C+4, against the model's same-tick allocate. The
//        rank does not lengthen this path — an allocate never enters it. The
//        miss->fetch path itself carries no divergence past that point:
//        `l1_mshr` issues the request off its own allocate.
//   D-D  STORE CADENCE. One store per 6 cycles at the beat floor — the SAME
//        figure as any other port-consuming command, so the store's period is
//        D-B's and the write path no longer carries a divergence of its own.
//        The two record slots (THE WRITE-THROUGH PATH above) are what removed
//        it: they sustain one record per ceil((N+5)/2) cycles, under the client
//        face's rate at every N. The model still prices a store at N+6, the
//        realignment of the single-slot shape, and its variant arm measures
//        N+1; the RTL's remaining cycle against that arm is the client face's
//        outcome-at-grant (D-B), not the record path.
//   D-E  FILL DELIVERY. Install granted B+5, install complete B+12, primary
//        GATHER granted B+13, lanes written B+N+16 — the install-then-replay
//        shape `l1_data_array`'s entry registered, here with its exact
//        constants (the install's own four are exact; the replay's N is the
//        primary's lanes). The model delivers the line in the fill's own port
//        operation.
//   D-F  CHAIN DRAIN. One member per ITS OWN N cycles: the rank adds a cycle of
//        LATENCY to each drain, not a cycle of PERIOD, because the candidate's
//        promotion (3 cycles behind a grant) and the port's regrant (N cycles)
//        still gate the successor, and the rank's load overlaps both. A chain of
//        STORE secondaries is the one exception, and only at the beat floor:
//        it is drain-paced rather than face-paced, so the record path's
//        ceil((N+5)/2) becomes the binding term and members drain one per 5
//        cycles instead of 4. From N = 5 upward the port's own N binds again.
//   D-G  EVERY INSTALL PINS. §5.3.1's narrowed rule; the sim still pins only a
//        CHAINED fill (`complete_fill`: `pinned = next_in_chain != INVALID`).
//        The spec is the contract (rule 1) and the pin is load-bearing for
//        data correctness in the split install/delivery shape, so the RTL pins
//        every install and the model is realigned.
//   D-H  THE SIM'S `fill_installed_set_` is a same-tick wire; here the
//        equivalent refusal is `l1_tag_array`'s `cmd_stall` for a command
//        presented on the install cycle, TAG_STALE for one already in flight,
//        and the same-row fill interlock for one waiting on the port. The
//        window is wider by the attempt's length.
//   D-I  RESIDENT SECONDARIES. §5.4 *Guaranteed* requires every later same-line
//        access to chain behind the fill "whether the load finds the line
//        already resident"; this module implements that (RESIDENCY IS NOT THE
//        HIT CONDITION above), and the model serves a resident access on
//        residency alone (`L1Cache::process_load` / `process_store` take the hit
//        path off the tag verdict with no chain test). The spec is the contract
//        (rule 1), so the divergence is the MODEL's and is realigned there; the
//        cycle consequence is that an access the model prices as a hit is priced
//        here at its chain turn. It costs entries, not just cycles — a run of
//        same-line accesses over a live chain occupies one MSHR each.
//   D-J  THE READ HOLD BEHIND AN IN-CACHE RECORD. §5.3.2's read-ordering screen
//        lives in the transport and can only see a record the head slot has
//        published, so this module holds a miss's ALLOCATE — and with it the
//        external read it issues — while a record the screen cannot yet see
//        names the same line (THE RECORD LEDGER'S OTHER JOB). The model needs no
//        such hold: its screen sits inside `L1Cache`, on the same side of the
//        boundary as the record, so nothing is ever invisible to it. The
//        divergence is a hold of at most the record's compose run, on a
//        same-line miss behind a store only.
//
// ---------------------------------------------------------------------
// SPEC-SILENT / FLAGGED, NOT DECIDED HERE
//
//   - LAUNCH-BOUNDARY INVALIDATION. The spec defines no cache invalidate
//     operation and does not say whether L1 contents survive a kernel launch.
//     `l1_tag_array` clears validity on reset and nowhere else, and this
//     controller invents no invalidate port.
//   - KERNEL-COMPLETION IDLE (§5.6.1). `st_idle_q` publishes the CACHE-SIDE
//     half of the condition — no attempt in flight, no MSHR active, no fill
//     staged, no drain pending, no write record held. The TRANSPORT half is
//     `lsu_mem_if`'s own `transport_idle` (the write buffer empty, no read
//     staged, submitted or unclaimed, and no command on the wrapper face),
//     which travels beside this pin as `st_mem_transport_idle` /
//     `mem_transport_idle` up to `sm_top`. The two are never folded into one
//     signal: this module reports only what it can see, and a consumer that
//     wants the whole condition ANDs them.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them)
//
//   - `cmd_valid_q` and its fields are the coalescer's flop outputs, held
//     unchanged while `cmd_stall` is high, and low during reset.
//   - `cmd_line_addr_q` is a LINE address (the byte address shifted right by
//     $clog2(LINE_BYTES)); per-lane byte offsets index inside that one line
//     (§5.1's natural-alignment guarantee).
//   - Every active lane's byte offset addresses a naturally aligned access of
//     `cmd_size_q`; inactive lanes are don't-care.
//   - A command is re-presented after a `cmd_done_q` carrying `cmd_retry_q`,
//     and retired otherwise.
//   - `cmd_wbeat_q` carries the presented store's payload beat 0 until this
//     module pulses `cmd_dtake`, and beat p during dtake+p for the BEATS cycles
//     after it. The producer holds that schedule across the attempt's outcome —
//     the walk outlives the retire by two cycles — and a bounced attempt, which
//     takes no dtake, leaves beat 0 standing for the re-presentation.
//   - `ms_pay_rd_data` is the addressed payload column of the entry named on
//     `ms_pay_rd_idx`, combinationally, with no cycle of its own.
module lsu_l1 #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES        = 32,
    // Lanes carried per lane<->line beat; BEATS = LANES / BEAT_LANES.
    parameter int unsigned BEAT_LANES   = 8,
    // Direct-mapped sets and the line geometry.
    parameter int unsigned LINES        = 256,
    parameter int unsigned LINE_WORDS   = 32,
    parameter int unsigned WORD_W       = 32,
    parameter int unsigned ADDR_W       = lsu_pkg::ADDR_W,
    parameter int unsigned LINE_BYTES   = lsu_pkg::LINE_BYTES,
    // MSHR entries = the L1's transport read ids (§5.3.4).
    parameter int unsigned NUM_MSHRS    = lsu_pkg::NUM_MSHRS,
    parameter int unsigned MEM_ID_W     = lsu_pkg::MEM_ID_W,
    // Beats a fetched line returns in (§5.6.1).
    parameter int unsigned LINE_BEATS   = lsu_pkg::LINE_BEATS,
    // Opaque per-command tag: the gather-buffer / warp identity the writeback
    // is routed by. Carried through untouched.
    parameter int unsigned CLIENT_TAG_W = 16
) (
    input  logic                                 clk,
    input  logic                                 rst_n,

    // -----------------------------------------------------------------
    // Client face — command in (§5.3.3's registered command slot)
    // -----------------------------------------------------------------
    // REGISTERED forward (the coalescer's flop outputs). The data fields are
    // held unchanged from presentation through the outcome pulse; this module
    // keeps no copy. `cmd_valid_q` falls the cycle after acceptance
    // (`cmd_valid_q && !cmd_stall`) — a valid held into the outcome cycle
    // would be re-accepted, since `busy_q` clears on the edge that raises
    // `cmd_done_q` (see THE CLIENT FACE IS MEMORYLESS above).
    input  logic                                 cmd_valid_q,
    input  logic                                 cmd_is_store_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_q,
    // The coalescer's two slot lines and its seat, unmuxed (lsu_coalescer's
    // port note): the live compares below run on both and select the verdict.
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_lo_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_hi_q,
    input  logic                                 cmd_line_sel_q,
    input  logic [1:0]                           cmd_size_q,
    input  logic                                 cmd_signed_q,
    input  logic [LANES-1:0]                     cmd_mask_q,
    input  logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0] cmd_off_q,
    input  logic [CLIENT_TAG_W-1:0]              cmd_tag_q,

    // The store payload, one eight-lane beat group per cycle. Beat 0 stands
    // while the command is presented; `cmd_dtake` starts the producer's walk, so
    // beat p stands during cycle dtake+p (see THE PAYLOAD IS A BEAT BUS).
    input  logic [BEAT_LANES*WORD_W-1:0]         cmd_wbeat_q,

    // COMBINATIONAL backward (producer = this module, consumer = the
    // coalescer; asserted = blocking, so the slot must be held).
    output logic                                 cmd_stall,

    // COMBINATIONAL backward (producer = this module, consumer = the
    // coalescer). One pulse on the cycle a presented STORE's payload starts
    // being consumed — its array grant, or its chained-miss allocate.
    output logic                                 cmd_dtake,

    // -----------------------------------------------------------------
    // Client face — attempt outcome out
    // -----------------------------------------------------------------
    // REGISTERED forward, one pulse per resolved attempt. `cmd_retry_q` = the
    // producer must re-present the same command (LINE_PINNED / TAG_STALE);
    // otherwise the command is retired.
    output logic                                 cmd_done_q,
    output logic                                 cmd_retry_q,
    output logic [1:0]                           cmd_reason_q,

    // -----------------------------------------------------------------
    // Client face — gather-buffer writeback qualification
    // -----------------------------------------------------------------
    // The extraction's valid, on `l1_data_array`'s own result schedule: its
    // `out_valid_q` qualified by `out_op_q == GATHER`, both flop outputs. The
    // data, mask and tag travel from the array to the gather buffers directly
    // (they never enter this module).
    output logic                                 gb_valid_q,

    // -----------------------------------------------------------------
    // l1_tag_array face
    // -----------------------------------------------------------------
    output logic                                 tg_cmd_valid,
    output logic [$clog2(LINES)-1:0]             tg_cmd_set,
    output logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0] tg_cmd_tag,
    output logic                                 tg_ins_valid,
    output logic [$clog2(LINES)-1:0]             tg_ins_set,
    output logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0] tg_ins_tag,
    input  logic                                 tg_lu_valid_q,
    input  logic                                 tg_lu_hit_q,
    input  logic                                 tg_lu_line_valid_q,
    input  logic [ADDR_W-$clog2(LINES)-$clog2(LINE_BYTES)-1:0] tg_lu_rtag_q,
    input  logic                                 tg_cmd_stall,

    // -----------------------------------------------------------------
    // l1_pin_file face
    // -----------------------------------------------------------------
    output logic                                 pin_set_valid_q,
    output logic [$clog2(LINES)-1:0]             pin_set_set_q,
    output logic                                 pin_clr_valid_q,
    output logic [$clog2(LINES)-1:0]             pin_clr_set_q,
    output logic                                 pin_lu_q_valid,
    output logic [$clog2(LINES)-1:0]             pin_lu_q_set,
    input  logic                                 pin_lu_valid_q,
    input  logic                                 pin_lu_pinned_q,
    output logic                                 pin_fl_q_valid,
    output logic [$clog2(LINES)-1:0]             pin_fl_q_set,
    input  logic                                 pin_fl_valid_q,
    input  logic                                 pin_fl_pinned_q,

    // -----------------------------------------------------------------
    // l1_mshr face
    // -----------------------------------------------------------------
    output logic                                 ms_alloc_valid,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_alloc_line_addr,
    // The same line, unmuxed, for the MSHR's merge scan (the pair and seat
    // above, passed through): the scan compares both and selects.
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_alloc_line_addr_lo,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_alloc_line_addr_hi,
    output logic                                 ms_alloc_line_sel,
    output logic                                 ms_alloc_is_store,
    // The CONTROL column only (§5.3.1's request record minus the store words).
    output logic [2+1+LANES+LANES*$clog2(LINE_WORDS*WORD_W/8)
                  +CLIENT_TAG_W-1:0]             ms_alloc_meta,
    // The payload columns, one beat group per cycle over the four cycles after
    // a chained STORE secondary's allocate. A load allocate never drives it.
    output logic                                 ms_pay_wr_valid_q,
    output logic [$clog2(LANES/BEAT_LANES)-1:0]  ms_pay_wr_beat_q,
    output logic [BEAT_LANES*WORD_W-1:0]         ms_pay_wr_data_q,
    input  logic                                 ms_alloc_done_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]         ms_alloc_idx_q,
    input  logic                                 ms_alloc_secondary_q,
    output logic                                 ms_rel_valid_q,
    output logic [$clog2(NUM_MSHRS)-1:0]         ms_rel_idx_q,
    output logic                                 ms_erd_req_valid,
    output logic [$clog2(NUM_MSHRS)-1:0]         ms_erd_req_idx,
    input  logic                                 ms_erd_valid_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_erd_line_addr_q,
    input  logic                                 ms_erd_is_store_q,
    input  logic                                 ms_erd_secondary_q,
    input  logic                                 ms_erd_chained_q,
    input  logic [2+1+LANES+LANES*$clog2(LINE_WORDS*WORD_W/8)
                  +CLIENT_TAG_W-1:0]             ms_erd_meta_q,
    input  logic                                 ms_drain_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]         ms_drain_idx_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0] ms_drain_line_addr_q,
    input  logic                                 ms_drain_is_store_q,
    input  logic                                 ms_drain_last_q,
    input  logic [2+1+LANES+LANES*$clog2(LINE_WORDS*WORD_W/8)
                  +CLIENT_TAG_W-1:0]             ms_drain_meta_q,
    // The drained entry's payload columns, one beat group per cycle. THE WHOLE
    // FACE IS NOT REGISTERED FORWARD — the second documented exception on this
    // boundary, beside `ms_pay_rd_data` itself. The address pair is a
    // COMBINATIONAL SELECT OF FLOPS, not a flop output (hence no `_q`): the
    // index is the one the ARRAY COMMAND RANK captured at the drain's load, read
    // live on the grant cycle and out of the payload register afterwards — never
    // the always-published candidate, which can move to another chain
    // mid-replay. `ms_pay_rd_data` is the asynchronous LUTRAM read
    // `prim_ram_mlab` sells, captured in the array's record row the same cycle,
    // adding no cycle and no stage. The captured window is the replay, not the
    // cycle: outside it the address parks and nothing reads the data.
    output logic [$clog2(NUM_MSHRS)-1:0]         ms_pay_rd_idx,
    output logic [$clog2(LANES/BEAT_LANES)-1:0]  ms_pay_rd_beat,
    input  logic [BEAT_LANES*WORD_W-1:0]         ms_pay_rd_data,
    input  logic [NUM_MSHRS-1:0]                 ms_fill_ready_q,
    input  logic [NUM_MSHRS-1:0]                 ms_active_q,
    input  logic                                 ms_alloc_full,
    // COMBINATIONAL interrogation (the `alloc_full` idiom): the line address
    // presented on `ms_alloc_line_addr` matches a valid entry, so an access to
    // it would MERGE as a secondary rather than start a new chain (§5.3.1).
    // Read as "a same-line chain still holds un-drained members", it is the
    // whole of §5.4's chaining condition: it forks a store miss between chaining
    // and writing around (§5.3), AND it is what keeps a RESIDENT same-line
    // access off the direct path (RESIDENCY IS NOT THE HIT CONDITION). The
    // disposition's copy is REGISTERED with the verdict (see THE FORK IS
    // REGISTERED HERE), so the rank's load never reads this wire; the act reads
    // it live only to refuse a disposition the chain has outlived.
    input  logic                                 ms_alloc_merge,
    // COMBINATIONAL companion of `ms_alloc_merge`: WHICH entry that allocate
    // would link onto. It is what makes the chain-growth verdict below an
    // index equality instead of a line-address compare.
    input  logic [$clog2(NUM_MSHRS)-1:0]         ms_alloc_tail_idx,

    // -----------------------------------------------------------------
    // l1_data_array face
    // -----------------------------------------------------------------
    // REGISTERED forward: THE ARRAY COMMAND RANK's flop outputs. Nothing
    // combinational from the client slot, the MSHR's interrogation outputs or
    // the fill FSM reaches an array pin — the arbitration and the operand mux
    // run one cycle earlier, into this rank.
    output logic                                 ar_valid_q,
    output logic [1:0]                           ar_op_q,
    output logic                                 ar_compose_only_q,
    output logic [1:0]                           ar_size_q,
    output logic                                 ar_signed_q,
    output logic [LANES-1:0]                     ar_mask_q,
    output logic [$clog2(LINES)-1:0]             ar_row_q,
    output logic [LANES*$clog2(LINE_WORDS*WORD_W/8)-1:0] ar_off_q,
    output logic [CLIENT_TAG_W-1:0]              ar_tag_q,
    // The payload beat pin. Not a rank field: a 2:1 between the client's beat
    // bus and the drained entry's payload column, steered by the source the
    // GRANT captured, with beat p standing during grant+p (see THE PAYLOAD IS A
    // BEAT BUS). Both sources are settled for the whole cycle, so the array's
    // registered-command contract stands.
    output logic [BEAT_LANES*WORD_W-1:0]         ar_payload_beat_q,
    input  logic                                 ar_out_valid_q,
    input  logic [1:0]                           ar_out_op_q,
    input  logic                                 ar_tap_valid_q,
    input  logic [LINE_WORDS*WORD_W-1:0]         ar_tap_data_q,
    input  logic [LINE_WORDS*WORD_W/8-1:0]       ar_tap_be_q,
    // The array's end-of-run marker, coincident with the last `ar_tap_valid_q`
    // pulse of a scatter. It is what closes the write-through record, so this
    // module holds no beat arithmetic of its own for the tap run.
    input  logic                                 ar_tap_last_q,
    input  logic                                 ar_cmd_stall,

    // -----------------------------------------------------------------
    // l1_fill_skid face (head observation only — the beats themselves go
    // straight to the array, and the array's `fill_beat_taken` is the pop)
    // -----------------------------------------------------------------
    input  logic                                 sk_head_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]         sk_head_idx_q,
    input  logic [$clog2(LINE_BEATS)-1:0]        sk_head_beat_q,

    // -----------------------------------------------------------------
    // lsu_mem_cluster face — response metadata and the write slot
    // -----------------------------------------------------------------
    input  logic                                 mem_rd_resp_valid_q,
    input  logic [MEM_ID_W-1:0]                  mem_rd_resp_id_q,
    input  logic [ADDR_W-1:0]                    mem_rd_resp_addr_q,
    output logic                                 mem_rd_resp_pop,
    output logic                                 mem_wr_req_valid_q,
    output logic [ADDR_W-1:0]                    mem_wr_req_addr_q,
    output logic [LINE_WORDS*WORD_W-1:0]         mem_wr_req_data_q,
    output logic [LINE_WORDS*WORD_W/8-1:0]       mem_wr_req_be_q,
    input  logic                                 mem_wr_req_stall,

    // -----------------------------------------------------------------
    // Status out (REGISTERED forward, observability)
    // -----------------------------------------------------------------
    // §5.6.1's kernel-completion condition, cache side only (see the header's
    // FLAGGED section): no attempt in flight, no MSHR active, no fill staged
    // or installing, no drain pending, no write record held.
    output logic                                 st_idle_q,
    // Per-cycle stall attribution for the §5.3 counters:
    //   [0] PORT_BUSY   [1] MSHR_FULL   [2] WRITE_BUFFER_FULL
    //   [3] the §5.3 fill/lookup command refusal
    output logic [3:0]                           st_stall_q
);

    // ---- geometry -----------------------------------------------------------
    localparam int unsigned SET_W     = $clog2(LINES);
    localparam int unsigned OFF_W     = $clog2(LINE_WORDS*WORD_W/8);
    localparam int unsigned LADR_W    = ADDR_W - $clog2(LINE_BYTES);
    localparam int unsigned TAG_W     = ADDR_W - SET_W - $clog2(LINE_BYTES);
    localparam int unsigned IDX_W     = $clog2(NUM_MSHRS);
    localparam int unsigned BEATS     = LANES / BEAT_LANES;
    localparam int unsigned LINE_BE_W = LINE_WORDS * WORD_W / 8;
    localparam int unsigned BOFF_W    = $clog2(LINE_BYTES);

    // The opaque MSHR request record. The layout is THIS module's — §5.3.1's
    // *Simulator note* names the same set of fields and `l1_mshr` stores them
    // untouched. Offsets ascend from bit 0.
    //
    // The record is in TWO PIECES, because the two travel on different faces:
    // the CONTROL column, written whole at the allocate and read whole at the
    // drain's rank load, and the PAYLOAD columns, written and read one
    // eight-lane beat group at a time. Only the control column is a field
    // layout; a payload column is just a beat.
    localparam int unsigned M_TAG      = 0;
    localparam int unsigned M_OFF      = M_TAG  + CLIENT_TAG_W;
    localparam int unsigned M_MASK     = M_OFF  + LANES*OFF_W;
    localparam int unsigned M_SGN      = M_MASK + LANES;
    localparam int unsigned M_SIZE     = M_SGN  + 1;
    localparam int unsigned META_CTL_W = M_SIZE + 2;

    // The payload beat pointer. One phase group of store words — BEAT_LANES *
    // WORD_W bits, the quantity every consumer of a store's payload takes per
    // cycle — is named by PCOL_W bits of column index.
    localparam int unsigned PCOL_W     = $clog2(BEATS);
    localparam logic [PCOL_W-1:0] PCOL_ONE  = {{(PCOL_W-1){1'b0}}, 1'b1};
    localparam int unsigned BEATS_M1       = BEATS - 1;
    localparam logic [PCOL_W-1:0] PCOL_LAST = BEATS_M1[PCOL_W-1:0];

    // `l1_data_array`'s operation encoding, restated (it is a localparam
    // there, and the package layer is a forest — a third home for a 2-bit
    // encoding would be a third thing to keep in sync, so this is the one
    // restatement and it names its source).
    localparam logic [1:0] OP_GATHER  = 2'd0;
    localparam logic [1:0] OP_SCATTER = 2'd1;
    localparam logic [1:0] OP_FILL    = 2'd2;

    // Attempt outcomes on the client response channel.
    localparam logic [1:0] RSN_OK     = 2'd0;
    localparam logic [1:0] RSN_PINNED = 2'd1;
    localparam logic [1:0] RSN_STALE  = 2'd2;

    // Elaboration guards. Static-assert idiom (as in the sibling units): an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME and costs nothing when it holds.
    localparam int BAD_LINES      = ((1 << SET_W) != LINES) ? 1 : 0;
    localparam int BAD_BEAT_LANES = (((LANES % BEAT_LANES) != 0)
                                     || (BEAT_LANES == 0)) ? 1 : 0;
    localparam int BAD_LANE_WORDS = (LANES != LINE_WORDS) ? 1 : 0;
    localparam int BAD_LINE_BYTES = ((LINE_WORDS*WORD_W/8) != LINE_BYTES)
                                    ? 1 : 0;
    localparam int BAD_FILL_RUN   = (BEATS != LINE_BEATS) ? 1 : 0;
    localparam int BAD_MSHR_COUNT = ((1 << IDX_W) != NUM_MSHRS) ? 1 : 0;
    localparam int BAD_ID_WIDTH   = (MEM_ID_W < IDX_W + 1) ? 1 : 0;
    // The payload beat pointer is a counter over the PHASE count, so the phases
    // must number a power of two of at least two — the same clause the payload
    // columns carry in `l1_mshr` and the beat walk carries in `lsu_coalescer`.
    localparam int BAD_BEAT_COUNT = (((1 << PCOL_W) != BEATS)
                                     || (BEATS < 2)) ? 1 : 0;
    generate
    if (BAD_LINES != 0) begin : g_lines_guard
        lsu_l1_lines_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_BEAT_LANES != 0) begin : g_beat_lanes_guard
        lsu_l1_beat_lanes_must_divide_the_lane_count u_static_assert ();
    end
    if (BAD_LANE_WORDS != 0) begin : g_lane_words_guard
        lsu_l1_lane_count_must_equal_the_line_word_count u_static_assert ();
    end
    if (BAD_LINE_BYTES != 0) begin : g_line_bytes_guard
        lsu_l1_line_geometry_must_agree_with_the_line_byte_count u_static_assert ();
    end
    // BEATS here is the INSTALL's run length and nothing else: a fill's walk is
    // the identity presence pattern, so it is always exactly BEATS beats and
    // must pop exactly one line of transport beats. A gather's or scatter's
    // occupancy N is set by its lanes' quarter spread (§5.3) and is not
    // constrained here — nothing in this module counts a client operation's
    // beats, which is why the phased walk needed no controller change.
    if (BAD_FILL_RUN != 0) begin : g_fill_run_guard
        lsu_l1_install_beat_run_must_equal_the_transport_line_beats u_static_assert ();
    end
    if (BAD_MSHR_COUNT != 0) begin : g_mshr_count_guard
        lsu_l1_mshr_count_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_ID_WIDTH != 0) begin : g_id_width_guard
        lsu_l1_transport_id_must_be_wider_than_the_mshr_index u_static_assert ();
    end
    if (BAD_BEAT_COUNT != 0) begin : g_beat_count_guard
        lsu_l1_phase_count_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    endgenerate

    // ---- the client slot, as pure slices ------------------------------------
    // Nothing here is stored. These are the producer's flop outputs, split the
    // way each sub-unit wants them (the split is the controller's job — every
    // sibling takes a set index, a tag or a line address, never an address).
    logic [SET_W-1:0]      cmd_set;
    logic [TAG_W-1:0]      cmd_tag_field;
    logic [META_CTL_W-1:0] cmd_meta;

    assign cmd_set       = cmd_line_addr_q[SET_W-1:0];
    assign cmd_tag_field = cmd_line_addr_q[LADR_W-1:SET_W];
    assign cmd_meta      = {cmd_size_q, cmd_signed_q, cmd_mask_q, cmd_off_q,
                            cmd_tag_q};

    // ---- the attempt rank ---------------------------------------------------
    // Four bits of disposition and one staleness flag. This is the ONLY state
    // an in-flight client command has here (see MEMORYLESS in the header).
    // The four dispositions. "DIRECT" is a resident line with no chain still
    // draining against it; anything else joins the chain, which is why the two
    // allocating kinds are named for the disposition and not for the tag answer.
    localparam logic [1:0] A_GATHER = 2'd0;   // load served directly
    localparam logic [1:0] A_SCATTER= 2'd1;   // store served directly
    localparam logic [1:0] A_STMISS = 2'd2;   // store chains or writes around
    localparam logic [1:0] A_LDMISS = 2'd3;   // load allocates

    logic       busy_q;
    logic       act_valid_q;
    logic [1:0] act_kind_q;
    logic       act_merge_q;
    logic       stale_q;

    // ---- the ARRAY COMMAND RANK ---------------------------------------------
    // The one registered rank between every requester and `l1_data_array`'s
    // command port. `ar_src_q` names who owns the presentation, so the grant's
    // side effects (the client retire, the MSHR release, the pin set/clear, the
    // write-path arm) fire off the GRANT and not off the load; `ar_rel_idx_q` /
    // `ar_last_q` / `ar_line_q` are the drain bookkeeping the load captured, and
    // `ar_grew_q` is the chain-growth shadow extended across the rank's wait.
    localparam logic [1:0] SRC_FILL   = 2'd0;
    localparam logic [1:0] SRC_PDRAIN = 2'd1;
    localparam logic [1:0] SRC_SDRAIN = 2'd2;
    localparam logic [1:0] SRC_HIT    = 2'd3;

    logic [1:0]        ar_src_q;
    logic [IDX_W-1:0]  ar_rel_idx_q;
    logic              ar_last_q;
    logic [LADR_W-1:0] ar_line_q;
    logic              ar_grew_q;
    logic              ar_src_drain;

    logic lu_accept;
    assign tg_cmd_valid   = cmd_valid_q && !busy_q;
    assign tg_cmd_set     = cmd_set;
    assign tg_cmd_tag     = cmd_tag_field;
    assign lu_accept      = tg_cmd_valid && !tg_cmd_stall;
    assign pin_lu_q_valid = lu_accept;
    assign pin_lu_q_set   = cmd_set;
    assign cmd_stall      = busy_q || tg_cmd_stall;

    // ---- the verdict cycle (C+2) --------------------------------------------
    // The LINE_PINNED conjunction meets here: `tg_lu_line_valid_q` and
    // `tg_lu_hit_q` from the tag array, `pin_lu_pinned_q` from the ledger, both
    // published for the same presentation cycle by construction. The store
    // fork is sampled here too, for the pin gate AND for the action — it is
    // registered into `act_merge_q`, whose safety argument is at that register.
    logic verdict_now;
    logic dz_miss;
    logic dz_chain;
    logic dz_direct;
    logic dz_pin_block;
    logic dz_stale;
    logic [1:0] dz_kind;

    // The two verdicts are ANDed rather than one being taken on trust: they
    // are aligned BY CONSTRUCTION (`l1_pin_file`'s ports were built on
    // `l1_tag_array`'s C+2 schedule), and the conjunction is what makes a
    // misalignment park the attempt instead of resolving it against a pin bit
    // that belongs to another cycle.
    assign verdict_now  = busy_q && tg_lu_valid_q && pin_lu_valid_q;
    assign dz_miss      = !tg_lu_hit_q;
    // RESIDENCY IS NOT ENOUGH TO BE SERVED IN PLACE (§5.4 *Guaranteed*). The tag
    // answers HIT from the install onward, but the chain that install completed
    // keeps draining afterwards, and "every later same-line access — load or
    // store — chains behind it as a secondary and drains against the installed
    // line in allocation order ... whether the load finds the line already
    // resident". So the disposition takes BOTH answers: an access is served
    // directly only when the line is resident AND no same-line chain still holds
    // an un-drained member. The chain answer is the MSHR's own same-line scan,
    // the very output the store-miss fork already reads — one wire, read at the
    // verdict cycle, registered into `act_merge_q` with everything else.
    assign dz_chain     = ms_alloc_merge;
    assign dz_direct    = !dz_miss && !dz_chain;
    // A written-around store miss reaches neither gate (§5.3.1); a chaining
    // store miss and every load miss reach both. A RESIDENT chaining access
    // reaches neither either, and must not: it installs no tag, so it cannot
    // evict the pinned line — which is its OWN line, since the chain it joins is
    // the chain whose install made the line resident.
    assign dz_pin_block = dz_miss && tg_lu_line_valid_q && pin_lu_pinned_q
                          && (!cmd_is_store_q || ms_alloc_merge);
    assign dz_stale     = stale_q;

    always_comb begin
        if (dz_direct) begin
            dz_kind = cmd_is_store_q ? A_SCATTER : A_GATHER;
        end else begin
            dz_kind = cmd_is_store_q ? A_STMISS : A_LDMISS;
        end
    end

    // ---- the fill FSM -------------------------------------------------------
    typedef enum logic [2:0] {
        F_IDLE,
        F_DESC,
        F_PIN,
        F_INSTALL,
        F_PDRAIN
    } fill_state_e;

    fill_state_e       fill_q;
    logic [IDX_W-1:0]  fill_idx_q;
    logic [SET_W-1:0]  fill_set_q;
    logic [TAG_W-1:0]  fill_tag_q;
    logic [1:0]        fill_warm_q;      // pin-query warm-up (2 cycles)
    logic              fill_head_start;
    logic              fill_defer_ok;
    logic              install_done;

    assign fill_head_start = sk_head_valid_q && (sk_head_beat_q == '0);
    // The verdict applies only after two full query cycles at this set; the
    // query is re-presented every cycle in F_PIN, so a parked fill re-tests the
    // ledger continuously and moves the cycle the pin clears.
    assign fill_defer_ok   = (fill_q == F_PIN) && fill_warm_q[1]
                             && pin_fl_valid_q && !pin_fl_pinned_q
                             && ms_fill_ready_q[fill_idx_q];
    assign install_done    = ar_out_valid_q && (ar_out_op_q == OP_FILL)
                             && (fill_q == F_INSTALL);

    assign pin_fl_q_valid = (fill_q == F_PIN);
    assign pin_fl_q_set   = fill_set_q;

    // The entry-read port belongs to the fill FSM alone: F_IDLE reads the
    // skid head's line address once, and F_INSTALL / F_PDRAIN re-read the same
    // entry every cycle so `ms_erd_meta_q` is live for the drain replay
    // without this module ever holding 1,299 bits.
    assign ms_erd_req_valid = (fill_head_start && (fill_q == F_IDLE))
                              || (fill_q == F_INSTALL) || (fill_q == F_PDRAIN);
    assign ms_erd_req_idx   = (fill_q == F_IDLE) ? sk_head_idx_q : fill_idx_q;

    // ---- the secondary-drain candidate and its suppression ------------------
    logic             rel_prev_valid_q;
    logic [IDX_W-1:0] rel_prev_idx_q;
    logic             sdrain_ok;

    // THE CANDIDATE MUST BE BLOCKED FOR THREE CYCLES AFTER THE RANK TAKES IT,
    // and each of the three terms covers one of them. The file keeps offering
    // an entry until its release is visible, and with the array command
    // registered the rank can free and reload in consecutive cycles, so a gap
    // anywhere here would drain the same entry twice:
    //   1. the rank HOLDS the drain (its load .. its grant) — the entry is
    //      spoken for but nothing has been released yet;
    //   2. the release is PRESENTED (grant+1) — the file still shows it valid
    //      to a same-cycle scan;
    //   3. the release has COMMITTED but the candidate rank, which lags the
    //      file by one cycle, still carries the pre-release answer (grant+2).
    // From grant+3 the offer names the promoted successor.
    assign sdrain_ok = ms_drain_valid_q
                       && !(ar_valid_q && ar_src_drain
                            && (ms_drain_idx_q == ar_rel_idx_q))
                       && !(ms_rel_valid_q   && (ms_drain_idx_q == ms_rel_idx_q))
                       && !(rel_prev_valid_q && (ms_drain_idx_q == rel_prev_idx_q));

    // ---- the write-through record path --------------------------------------
    // Two record slots (THE WRITE-THROUGH PATH in the header): the transport's
    // own write slot is the head, `sh_*_q` is the shadow. What lives up here is
    // the RECORD LEDGER — one line address per record reserved but not yet
    // accepted by the transport, two deep, in order. It is both halves of the
    // admission gate and of the read hold, and it is all flops, so the rank's
    // load cone never reaches the transport.
    logic [1:0]                   wrec_v_q;
    logic [2*LADR_W-1:0]          wrec_line_q;
    // THE RESERVATION'S FIRST CYCLE, HELD SEPARATELY FROM THE LEDGER. A push
    // taken on the rank's load edge would have to take its line address from
    // `ld_line` — the arbitration mux's own output, which the array's
    // combinational `cmd_stall` reaches through the load decision — and land it
    // in a ledger the fitter places by the alias comparators rather than by
    // that mux. P27 measured exactly that leg at 9.201 ns composed. So the push
    // is taken ONE EDGE LATER, off `ar_line_q`, and this bit is what the
    // reservation IS for its first cycle: it counts in the admission gate and
    // it is compared in the read hold, so the reservation is visible on the
    // same cycles it always was. See THE RESERVATION IS A CYCLE AHEAD OF THE
    // LEDGER at the ledger itself.
    logic                         wrec_pend_q;
    logic [LADR_W-1:0]            wthru_addr_q;
    logic                         tap_run_q;
    logic                         acc_shadow_q;
    logic                         sh_hold_q;
    logic [LINE_WORDS*WORD_W-1:0] sh_data_q;
    logic [LINE_BE_W-1:0]         sh_be_q;
    logic [ADDR_W-1:0]            sh_addr_q;
    logic                         wthru_free;
    logic                         wr_accept;
    logic                         wrec_blind_alias;

    // The occupancy the gate reads is the ledger PLUS the reservation that has
    // not reached it yet — two records may be outstanding, wherever they are
    // being held. `wrec_v_q` fills slot 0 first and the pop shifts, so
    // `wrec_v_q[0]` is "at least one" and `&wrec_v_q` is "two".
    assign wthru_free = !(wrec_v_q[0] && (wrec_v_q[1] || wrec_pend_q));
    assign wr_accept  = mem_wr_req_valid_q && !mem_wr_req_stall;

    // THE RECORD LEDGER'S OTHER JOB: §5.4's READ-BEHIND-WRITE SCREEN HAS A BLIND
    // SPOT INSIDE THIS MODULE, AND THIS IS WHERE IT IS CLOSED.
    //
    // §5.4 promises that a read is never presented to the external port before
    // every earlier overlapping write has been presented, and §5.3.2's screen is
    // the cache half of it. That screen scans the transport's write slot and its
    // queue — which is to say it scans a record only from the cycle the HEAD slot
    // publishes it. A record that is still being composed, or parked in the
    // SHADOW slot, or merely reserved by a SCATTER in the array command rank, is
    // inside this module and invisible there. A same-line load miss allocating in
    // that window issues its external read past a write it must follow.
    //
    // So the allocate — which is where the external read is issued (§5.3.1) —
    // WAITS while any record the screen cannot yet see names the command's line.
    // The ledger and the pending bit beside it hold exactly those records: a
    // reservation is marked at the SCATTER's rank load, the same cycle the
    // admission gate counts it, enters the ledger on the next edge, and is
    // popped at the transport's accept. Entry 0 is the oldest, and records reach the
    // transport strictly in order (IN ORDER, in the header), so entry 0 is the
    // one in the head slot whenever the head slot is valid — which is precisely
    // when the screen has taken over responsibility for it. That is the whole
    // qualifier: the hold covers the blind window and not one cycle more.
    //
    // Releasing at head-valid rather than at the accept is exact, not a
    // near-miss. A read released on the cycle the record stands in the head slot
    // reaches the transport's read queue the cycle after, is screened against a
    // slot that still holds the record, and waits there — §5.3.2's own mechanism,
    // now with nothing ahead of it that the screen cannot see.
    //
    // It holds the MISS COMMAND where §5.3.2's screen holds a QUEUED READ, and
    // that is strictly the more conservative of the two: inside the cache the
    // read has no existence separate from the allocate that issues it, so the
    // allocate is the only thing there is to hold. Progress is unconditional —
    // records drain to the transport with no dependence on the client face, so
    // the hold always clears.
    // THE PENDING RESERVATION IS THE THIRD ENTRY SCANNED, and it is what makes
    // the one-edge-late push invisible here. During the cycle a reservation is
    // pending, its line stands in `ar_line_q` — the rank holds the command that
    // reserved it for the whole of that cycle, and a successor's load lands only
    // on the edge that ends it — so the compare is against a settled flop, on
    // exactly the cycle the ledger's own entry would otherwise have been
    // matched. It carries no head-slot exemption and needs none: a record one
    // edge old cannot be in the transport, and whenever the push that follows
    // lands in slot 0 the exemption's own term is low anyway (a push reaches
    // slot 0 only after an accept, which clears `mem_wr_req_valid_q` on the same
    // edge).
    // Computed against BOTH of the coalescer's slot lines, the seat selecting
    // the verdict: the three compares are the head of this unit's live cone,
    // and a 2:1 ahead of them would put the seat's own select in series with
    // every one (the coalescer's port note).
    logic wrec_blind_alias_lo;
    logic wrec_blind_alias_hi;
    assign wrec_blind_alias_lo =
        (wrec_v_q[0] && !mem_wr_req_valid_q
         && (wrec_line_q[0 +: LADR_W] == cmd_line_addr_lo_q))
        || (wrec_v_q[1] && (wrec_line_q[LADR_W +: LADR_W] == cmd_line_addr_lo_q))
        || (wrec_pend_q && (ar_line_q == cmd_line_addr_lo_q));
    assign wrec_blind_alias_hi =
        (wrec_v_q[0] && !mem_wr_req_valid_q
         && (wrec_line_q[0 +: LADR_W] == cmd_line_addr_hi_q))
        || (wrec_v_q[1] && (wrec_line_q[LADR_W +: LADR_W] == cmd_line_addr_hi_q))
        || (wrec_pend_q && (ar_line_q == cmd_line_addr_hi_q));
    assign wrec_blind_alias = cmd_line_sel_q ? wrec_blind_alias_hi
                                             : wrec_blind_alias_lo;

    // ---- port requests, resolved at the RANK'S LOAD POINT -------------------
    // EVERY TERM IS A FUNCTION OF FLOPS ALONE. None reads `ar_cmd_stall` and
    // none reaches through a sibling's combinational output: the store fork
    // rides `act_merge_q` (registered at the verdict, see THE FORK IS
    // REGISTERED) rather than the MSHR's live comparator bank, and the drain
    // terms read only the file's registered candidate. That is what keeps the
    // load's select tree three levels deep instead of eight.
    logic act_needs_port;
    logic act_store_port;
    logic fill_row_conflict;
    logic req_fill;
    logic req_pdrain;
    logic req_sdrain;
    logic req_hit;

    assign act_store_port = act_valid_q
                            && ((act_kind_q == A_SCATTER)
                                || ((act_kind_q == A_STMISS) && !act_merge_q));
    assign act_needs_port = act_valid_q
                            && ((act_kind_q == A_GATHER) || act_store_port);

    // THE SAME-ROW FILL INTERLOCK. A fill that is installing into this
    // command's set will replace the line the command's verdict described, and
    // the array's turnaround rule releases a same-row reader the cycle AFTER
    // the writer's final compose write — which for an install, whose run is a
    // fixed four beats, is exactly its completion cycle — so without this term
    // a HIT could be granted the moment the eviction lands and extract the
    // wrong line. The attempt
    // waits here and is then bounced by `stale_q`, which the same install sets
    // one cycle later: the two terms are contiguous, so no cycle is uncovered.
    // Compose-only scatters are blocked too, though they write nothing, because
    // one uniform rule is worth more than a residency-dependent one.
    assign fill_row_conflict = (fill_q == F_INSTALL) && (fill_set_q == cmd_set);

    assign req_fill   = fill_defer_ok;
    // The replay's operand record is `ms_erd_meta_q`, kept live by the
    // per-cycle entry read above; the qualifier is what makes that a stated
    // dependence rather than a schedule the reader has to re-derive.
    assign req_pdrain = ms_erd_valid_q
                        && (((fill_q == F_INSTALL) && install_done)
                            || (fill_q == F_PDRAIN));
    assign req_sdrain = sdrain_ok
                        && (!ms_drain_is_store_q || wthru_free);
    assign req_hit    = act_needs_port && !stale_q && !fill_row_conflict
                        && (!act_store_port || wthru_free);

    // ---- the rank's load rule ------------------------------------------------
    // The rank is reloadable on any cycle it is empty OR is being granted, so a
    // stream of operations still turns over at the port's own cadence; a
    // refused presentation simply holds. This is the ONE place `ar_cmd_stall`
    // is read, and it terminates in the rank's load enable rather than in an
    // operand path.
    logic rank_free;
    logic ld_fill;
    logic ld_pdrain;
    logic ld_sdrain;
    logic ld_hit;
    logic ld_any;

    assign rank_free  = !ar_valid_q || !ar_cmd_stall;
    assign ld_fill    = rank_free && req_fill;
    assign ld_pdrain  = rank_free && !req_fill && req_pdrain;
    assign ld_sdrain  = rank_free && !req_fill && !req_pdrain && req_sdrain;
    assign ld_hit     = rank_free && !req_fill && !req_pdrain && !req_sdrain
                        && req_hit;
    assign ld_any     = ld_fill || ld_pdrain || ld_sdrain || ld_hit;

    // ---- the rank's data, muxed from registered sources ---------------------
    // The mux runs ONCE, into the rank, and the array sees only the rank's
    // flops. A HIT's operands come from the client slot, a secondary drain's
    // from `ms_drain_meta_q`, the primary's replay from `ms_erd_meta_q`, and a
    // FILL needs none of them — its data comes off the skid, so its operand
    // fields are driven to zero rather than to a don't-care.
    //
    // ONLY THE CONTROL COLUMN CROSSES THIS MUX. The store words never enter the
    // rank at all; they reach the array a beat at a time on `ar_payload_beat_q`
    // (see THE PAYLOAD IS A BEAT BUS), which is why a 275-bit select is the
    // whole of it.
    logic [META_CTL_W-1:0] drain_ctl_sel;

    always_comb begin
        drain_ctl_sel = '0;
        if (ld_pdrain) begin
            drain_ctl_sel = ms_erd_meta_q;
        end else if (ld_sdrain) begin
            drain_ctl_sel = ms_drain_meta_q;
        end
    end

    logic [1:0]              ld_op;
    logic                    ld_compose_only;
    logic [1:0]              ld_size;
    logic                    ld_signed;
    logic [LANES-1:0]        ld_mask;
    logic [SET_W-1:0]        ld_row;
    logic [LANES*OFF_W-1:0]  ld_off;
    logic [CLIENT_TAG_W-1:0] ld_tag;
    logic [1:0]              ld_src;
    logic [IDX_W-1:0]        ld_rel_idx;
    logic                    ld_last;
    logic [LADR_W-1:0]       ld_line;

    always_comb begin
        ld_op           = OP_GATHER;
        ld_compose_only = 1'b0;
        ld_size         = 2'd0;
        ld_signed       = 1'b0;
        ld_mask         = '0;
        ld_row          = '0;
        ld_off          = '0;
        ld_tag          = '0;
        ld_src          = SRC_HIT;
        ld_rel_idx      = '0;
        ld_last         = 1'b0;
        ld_line         = '0;
        if (ld_fill) begin
            ld_op   = OP_FILL;
            ld_row  = fill_set_q;
            ld_src  = SRC_FILL;
            ld_line = {fill_tag_q, fill_set_q};
        end else if (ld_pdrain || ld_sdrain) begin
            // A chain primary is always a load (§5.3), so the replay is a
            // GATHER; a secondary is whichever its allocation recorded.
            ld_op      = (ld_sdrain && ms_drain_is_store_q) ? OP_SCATTER
                                                            : OP_GATHER;
            ld_line    = ld_pdrain ? ms_erd_line_addr_q : ms_drain_line_addr_q;
            ld_row     = ld_line[SET_W-1:0];
            ld_size    = drain_ctl_sel[M_SIZE +: 2];
            ld_signed  = drain_ctl_sel[M_SGN];
            ld_mask    = drain_ctl_sel[M_MASK +: LANES];
            ld_off     = drain_ctl_sel[M_OFF  +: LANES*OFF_W];
            ld_tag     = drain_ctl_sel[M_TAG  +: CLIENT_TAG_W];
            ld_src     = ld_pdrain ? SRC_PDRAIN : SRC_SDRAIN;
            ld_rel_idx = ld_pdrain ? fill_idx_q : ms_drain_idx_q;
            ld_last    = ld_pdrain ? !ms_erd_chained_q : ms_drain_last_q;
        end else if (ld_hit) begin
            ld_op           = cmd_is_store_q ? OP_SCATTER : OP_GATHER;
            ld_compose_only = (act_kind_q == A_STMISS);
            ld_row          = cmd_set;
            ld_size         = cmd_size_q;
            ld_signed       = cmd_signed_q;
            ld_mask         = cmd_mask_q;
            ld_off          = cmd_off_q;
            ld_tag          = cmd_tag_q;
            ld_src          = SRC_HIT;
            ld_line         = cmd_line_addr_q;
        end
    end

    // ---- the grant, one cycle later, off the rank's own flops ---------------
    logic ar_grant;
    logic grant_fill;
    logic grant_hit;
    logic grant_drain;
    logic grant_scatter;

    assign ar_grant      = ar_valid_q && !ar_cmd_stall;
    assign ar_src_drain  = (ar_src_q == SRC_PDRAIN) || (ar_src_q == SRC_SDRAIN);
    assign grant_fill    = ar_grant && (ar_src_q == SRC_FILL);
    assign grant_hit     = ar_grant && (ar_src_q == SRC_HIT);
    assign grant_drain   = ar_grant && ar_src_drain;
    assign grant_scatter = ar_grant && (ar_op_q == OP_SCATTER);

    // ---- the MSHR allocate --------------------------------------------------
    // Presented from the act rank; `ms_alloc_full` is interrogated the same
    // cycle (§5.3.1's `MSHR_FULL` as a one-cycle stall, not a round trip). A
    // written-around store miss never reaches here.
    //
    // AN ALLOCATE IS HELD FOR THE CYCLE A CHAIN-CLOSING PIN CLEAR IS PRESENTED,
    // and that one cycle is the whole of the rule. The clear rides the LAST
    // member's release, and a release is PRESENTED for one cycle before the
    // file's valid bit falls — so on exactly that cycle the same-line scan still
    // matches the departing tail and a merging allocate would link onto a chain
    // whose pin is already committed to drop, orphaning itself behind it. The
    // growth suppression cannot reach that cycle: `chain_grew` is evaluated at
    // the drain's GRANT, one cycle earlier, and the clear pulse is a flop from
    // then on. Holding the allocate lands the attempt one cycle later, where the
    // tail's valid bit has fallen and the scan gives the honest answer — a fresh
    // primary if the chain is gone, the surviving tail if it is not.
    // `pin_clr_valid_q` is a register, so this reaches no combinational cone at
    // all, and least of all the array command rank's load.
    //
    // AND A CHAINING DISPOSITION WHOSE CHAIN IS GONE IS BOUNCED, NOT ALLOCATED.
    // `act_merge_q` is the verdict cycle's answer and can only fall 1 -> 0 (THE
    // FORK IS REGISTERED). For a MISS the fall is unreachable — it needs the
    // chain's last drain, which follows the install whose tag write sets
    // `stale_q` and bounces the attempt first. A RESIDENT chaining access has no
    // such install ahead of it, so for it the fall IS reachable, and acting on
    // the stale answer would allocate a STORE PRIMARY — the one entry §5.3.1
    // says cannot exist ("chain primaries are always loads"). The attempt is
    // therefore bounced and re-presented against a fresh verdict, which finds
    // the line resident with no chain and serves it in place. The live answer is
    // read here only to REFUSE; the rank's load still sees `act_merge_q` alone,
    // and the file's comparator bank is already a live read on this cycle for
    // the chain-growth verdict, so this consumer adds no cone the act did not
    // have.
    logic act_needs_alloc;
    logic act_chain_gone;

    assign act_chain_gone  = act_valid_q && act_merge_q && !ms_alloc_merge;
    assign act_needs_alloc = act_valid_q && !stale_q && !pin_clr_valid_q
                             && !act_chain_gone && !wrec_blind_alias
                             && ((act_kind_q == A_LDMISS)
                                 || ((act_kind_q == A_STMISS) && act_merge_q));

    assign ms_alloc_valid     = act_needs_alloc && !ms_alloc_full;
    assign ms_alloc_line_addr    = cmd_line_addr_q;
    assign ms_alloc_line_addr_lo = cmd_line_addr_lo_q;
    assign ms_alloc_line_addr_hi = cmd_line_addr_hi_q;
    assign ms_alloc_line_sel     = cmd_line_sel_q;
    assign ms_alloc_is_store  = cmd_is_store_q;
    assign ms_alloc_meta      = cmd_meta;

    // ---- THE PAYLOAD IS A BEAT BUS -------------------------------------------
    // A store's 32 lane words never exist as one bus anywhere in this module.
    // They travel 8 lanes at a time, because every consumer takes them 8 lanes
    // at a time: the array's select stage reads the operand record one PHASE
    // GROUP per beat in ascending order (§5.3's normative walk), and the MSHR's
    // payload columns are written and read at that same granularity.
    //
    // THREE CONSUMERS, ONE PRODUCER SCHEDULE. `cmd_dtake` marks the cycle a
    // presented store's payload starts being consumed, and the coalescer then
    // stands beat p on `cmd_wbeat_q` during dtake+p:
    //   STORE HIT / WRITE-AROUND   dtake is the array GRANT, and the array's own
    //     row burst takes beat p at the edge ending grant+p — exactly the pin's
    //     schedule, with no handshake between them.
    //   CHAINED STORE SECONDARY    dtake is the ALLOCATE, and the four beats are
    //     registered onto the MSHR's payload write face over the four cycles
    //     after it.
    //   STORE-SECONDARY DRAIN      not a client attempt at all: the payload comes
    //     back out of the MSHR's columns, addressed by the drain, on the same
    //     grant-relative schedule the array expects.
    //
    // THE SOURCE AND THE INDEX ARE CAPTURED AT THE GRANT, NOT READ LIVE. The
    // rank is reloadable on the grant cycle itself, so from grant+1 `ar_src_q`
    // and `ar_rel_idx_q` describe the SUCCESSOR — a live read of either would
    // switch the stream mid-payload. Both are therefore a 2:1 between the live
    // rank and a register the grant loaded, which is the same shape the
    // producer's own `dsel_q` takes for the same reason. THE 2:1 IS STEERED BY
    // `pay_run_q`, NOT BY THE GRANT: both selects are equivalent to a
    // grant-steered one over every cycle whose value is captured, because
    // `pay_run_q` is 0 on every grant cycle (it is set at a grant, cleared at
    // grant+BEATS-1, and the earliest regrant is grant+N with N >= BEATS) and 1
    // on exactly grant+1 .. grant+BEATS-1, the rest of the capture window. The
    // remaining cycles are idle ones nothing captures — the array takes the pin
    // only on grant .. grant+BEATS-1, and the MSHR's payload read contract binds
    // only inside that same window. Steering on the counter is what keeps the
    // array's backward `cmd_stall`, which `ar_grant` carries, out of the payload
    // read-address cone.
    //
    // THE COUNTER IS FREE OF ARBITRATION. Every grant restarts it and the
    // array's earliest regrant is the retiring operation's cycle grant+N with
    // N >= BEATS, so the walk always retires before the next grant reloads it —
    // one counter serves all three scatter variants and stands at 0 on every
    // grant cycle, which is what puts beat 0 on the pin combinationally.
    localparam logic [1:0] PSRC_NONE   = 2'd0;
    localparam logic [1:0] PSRC_CLIENT = 2'd1;
    localparam logic [1:0] PSRC_DRAIN  = 2'd2;

    logic [1:0]        pay_src_now;
    logic [1:0]        pay_src_q;
    logic [1:0]        pay_src;
    logic [PCOL_W-1:0] pay_beat_q;
    logic              pay_run_q;
    logic [IDX_W-1:0]  pay_idx_q;

    // A FILL and a GATHER have no payload, and a PRIMARY drain is always a load
    // (§5.3), so PSRC_DRAIN can only be a secondary's — which is why the MSHR's
    // entry-read port carries no payload columns at all.
    always_comb begin
        pay_src_now = PSRC_NONE;
        if (ar_op_q == OP_SCATTER) begin
            pay_src_now = (ar_src_q == SRC_HIT) ? PSRC_CLIENT : PSRC_DRAIN;
        end
    end

    // Live rank while the burst is not running (the grant cycle is one of
    // those), the grant-loaded register while it is — see THE 2:1 IS STEERED BY
    // `pay_run_q` above for why that is the grant-steered select on every cycle
    // that matters.
    assign pay_src = pay_run_q ? pay_src_q : pay_src_now;

    always_comb begin
        case (pay_src)
            PSRC_CLIENT: ar_payload_beat_q = cmd_wbeat_q;
            PSRC_DRAIN:  ar_payload_beat_q = ms_pay_rd_data;
            default:     ar_payload_beat_q = '0;
        endcase
    end

    // Same steering, same equivalence, and here it is load-bearing for TIMING:
    // the read address leaves the module into a LUTRAM, so keeping `ar_grant`
    // (and with it the array's combinational `cmd_stall`) out of this cone is
    // the point.
    assign ms_pay_rd_idx  = pay_run_q ? pay_idx_q : ar_rel_idx_q;
    assign ms_pay_rd_beat = pay_beat_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pay_beat_q <= '0;
            pay_run_q  <= 1'b0;
            pay_src_q  <= PSRC_NONE;
            pay_idx_q  <= '0;
        end else begin
            if (ar_grant) begin
                pay_src_q  <= pay_src_now;
                pay_idx_q  <= ar_rel_idx_q;
                pay_beat_q <= PCOL_ONE;
                pay_run_q  <= 1'b1;
            end else if (pay_run_q) begin
                if (pay_beat_q == PCOL_LAST) begin
                    pay_beat_q <= '0;
                    pay_run_q  <= 1'b0;
                end else begin
                    pay_beat_q <= pay_beat_q + PCOL_ONE;
                end
            end
        end
    end

    // ---- the MSHR payload column burst ---------------------------------------
    // A chained store secondary's four beats, captured off the client pin and
    // presented to the MSHR one column per cycle. The MSHR addresses them with
    // its own last-allocate index, so nothing here carries an entry index; the
    // client cadence (no two allocates closer than five cycles) is what keeps a
    // burst inside one allocate's window.
    logic              mpay_start;
    logic              mpay_run_q;
    logic [PCOL_W-1:0] mpay_beat_q;
    logic              mpay_cap;
    logic [PCOL_W-1:0] mpay_cap_beat;

    assign mpay_start    = ms_alloc_valid && cmd_is_store_q;
    assign mpay_cap      = mpay_start || mpay_run_q;
    assign mpay_cap_beat = mpay_start ? {PCOL_W{1'b0}} : mpay_beat_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mpay_run_q  <= 1'b0;
            mpay_beat_q <= '0;
        end else if (mpay_start) begin
            mpay_run_q  <= 1'b1;
            mpay_beat_q <= PCOL_ONE;
        end else if (mpay_run_q) begin
            if (mpay_beat_q == PCOL_LAST) begin
                mpay_run_q  <= 1'b0;
                mpay_beat_q <= '0;
            end else begin
                mpay_beat_q <= mpay_beat_q + PCOL_ONE;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ms_pay_wr_valid_q <= 1'b0;
        end else begin
            ms_pay_wr_valid_q <= mpay_cap;
        end
    end

    // no-reset: the write face's beat and data are read only while
    // ms_pay_wr_valid_q (reset) is set, and both are loaded by every capture.
    always_ff @(posedge clk) begin
        if (mpay_cap) begin
            ms_pay_wr_beat_q <= mpay_cap_beat;
            ms_pay_wr_data_q <= cmd_wbeat_q;
        end
    end

    // The producer's trigger. Exactly one pulse per store attempt that consumes
    // its payload: a store hit or write-around at its array grant, a chained
    // store miss at its allocate. The two are mutually exclusive per command —
    // a chaining store miss never enters the rank, and a store that does never
    // allocates — and a bounced attempt takes neither, which is what leaves
    // beat 0 standing for its re-presentation.
    assign cmd_dtake = (grant_hit && (ar_op_q == OP_SCATTER)) || mpay_start;

    // ---- the drain release and the pin clear --------------------------------
    // An entry is released one cycle after ITS drain's GRANT (the array latched
    // its operand record there), and the pin rides the release when the drained
    // entry is its chain's last — suppressed inside the chain-growth shadow.
    // Everything the release needs was captured into the rank at the load, so
    // none of it re-reads the MSHR here.
    // THE CHAIN-GROWTH VERDICT IS AN INDEX EQUALITY, NOT A LINE COMPARE.
    // The question is "did the chain I am about to close gain a member?", and
    // a merging allocate always links onto the chain's TAIL — which, when the
    // drain in the rank is its chain's last member, IS the entry that drain is
    // about to release. So the verdict is `alloc_tail_idx == ar_rel_idx_q`,
    // IDX_W bits of equality between two registered indices, and the whole
    // wide cone it replaces — the operand mux's `ld_line`, the priority
    // selects that steer it, and two LADR_W comparators — leaves the path.
    //
    // THREE TERMS, COVERING THREE CYCLE GROUPS, ALL AGAINST `ar_rel_idx_q`:
    //   NOW      the allocate presented THIS cycle. At the drain's grant this
    //            is Finding A's same-cycle case; while the rank waits it is
    //            the live watch.
    //   PREV     the allocate presented one cycle ago.
    //   PREV2    two cycles ago.
    // The last two exist because `ar_last_q` — `erd_chained_q` for a primary,
    // `drain_last_q` for a secondary — resolves against file state at the
    // start of the cycle BEFORE the rank's load, so allocates presented at the
    // load and the cycle before it are invisible to it. Evaluating them one
    // cycle later, against the now-registered `ar_rel_idx_q`, is what keeps
    // `ld_rel_idx` and the priority select out of the cone entirely.
    //
    // FIRING IS ALWAYS CORRECT AND NEVER OVER-BROAD. The equality names one
    // entry, so a growth on another chain cannot fire it; and if this chain
    // did gain a member, the new member is now its tail and clears the pin at
    // its own drain, so a suppressed clear is never a leaked pin.
    logic                 alloc_link_now;
    logic [1:0]           alloc_link_q;
    logic [2*IDX_W-1:0]   alloc_tail_q;
    logic                 chain_grew;

    assign alloc_link_now = ms_alloc_valid && ms_alloc_merge;

    assign chain_grew = ar_valid_q && ar_src_drain
                        && ((alloc_link_now && (ms_alloc_tail_idx
                                                == ar_rel_idx_q))
                            || (alloc_link_q[0]
                                && (alloc_tail_q[0 +: IDX_W] == ar_rel_idx_q))
                            || (alloc_link_q[1]
                                && (alloc_tail_q[IDX_W +: IDX_W]
                                    == ar_rel_idx_q)));

    // ---- the tag install ----------------------------------------------------
    // On the install's completion cycle and nowhere else: §5.3's
    // install-before-drain rule, so a partially installed line is never
    // gatherable and a command presented on this cycle is refused by the tag
    // array's own `cmd_stall` and re-presented against the post-fill tags.
    assign tg_ins_valid = install_done;
    assign tg_ins_set   = fill_set_q;
    assign tg_ins_tag   = fill_tag_q;

    // ---- the transport response metadata ------------------------------------
    // §5.3.4's disjoint head ownership: an id in this cache's range is popped,
    // one outside it is left for the copy engine. The L1's own completion
    // signal is the MSHR receipt (§5.3.4 — "a read's completion receipt is its
    // LAST beat"), so the pop is pure bookkeeping and takes the head as soon as
    // it appears, which keeps the shared queue drained without precluding the
    // skip discipline.
    logic resp_mine;
    assign resp_mine       = mem_rd_resp_valid_q
                             && (mem_rd_resp_id_q[MEM_ID_W-1:IDX_W] == '0);
    assign mem_rd_resp_pop = resp_mine;

    // =====================================================================
    // Sequential state
    // =====================================================================

    // ---- the client attempt -------------------------------------------------
    logic attempt_retire;
    logic attempt_bounce;

    // The attempt is RETIRED at the array grant, not at the rank's load: the
    // rank's operation is committed but the command may still have to be
    // bounced, and only the client slot can be re-presented. `stale_q` cannot
    // fire on a rank-held HIT — the same-row fill interlock refuses the LOAD
    // while an install to that row is pending, and a fill for that row cannot
    // be granted afterwards because the rank is holding the port request — so
    // the bounce needs no rank-abort arm. `act_chain_gone` cannot fire on one
    // either: it needs `act_merge_q`, and a disposition carrying it never asks
    // for the port.
    assign attempt_bounce = act_valid_q && (stale_q || act_chain_gone);
    assign attempt_retire = grant_hit || ms_alloc_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy_q      <= 1'b0;
            act_valid_q <= 1'b0;
            stale_q     <= 1'b0;
            cmd_done_q  <= 1'b0;
            cmd_retry_q <= 1'b0;
        end else begin
            cmd_done_q  <= 1'b0;
            cmd_retry_q <= 1'b0;

            if (lu_accept) begin
                busy_q  <= 1'b1;
                stale_q <= 1'b0;
            end

            // An install into this command's set invalidates the verdict for
            // the whole attempt window (see TAG_STALE in the header).
            if (busy_q && tg_ins_valid && (tg_ins_set == cmd_set)) begin
                stale_q <= 1'b1;
            end

            if (verdict_now) begin
                if (dz_stale || dz_pin_block) begin
                    busy_q      <= 1'b0;
                    act_valid_q <= 1'b0;
                    cmd_done_q  <= 1'b1;
                    cmd_retry_q <= 1'b1;
                end else begin
                    act_valid_q <= 1'b1;
                end
            end else if (attempt_bounce) begin
                busy_q      <= 1'b0;
                act_valid_q <= 1'b0;
                cmd_done_q  <= 1'b1;
                cmd_retry_q <= 1'b1;
            end else begin
                // The disposition is consumed by the rank's load; the command
                // itself stays in flight until that presentation is granted.
                if (ld_hit) begin
                    act_valid_q <= 1'b0;
                end
                if (attempt_retire) begin
                    busy_q      <= 1'b0;
                    act_valid_q <= 1'b0;
                    cmd_done_q  <= 1'b1;
                    cmd_retry_q <= 1'b0;
                end
            end
        end
    end

    // no-reset: the disposition and the response reason are read only while
    // act_valid_q / cmd_done_q (both reset) are set. THE FORK IS REGISTERED
    // HERE, with the verdict: `act_merge_q` takes the MSHR's same-line answer
    // at the verdict cycle — the same answer `dz_kind` conjoined with the tag
    // verdict — and the act uses it thereafter, which lifts the file's
    // comparator bank out of the rank's load cone.
    //
    // THE ANSWER CAN ONLY FALL 1 -> 0. A same-line allocation would need a
    // second client command and only one is ever in flight, so `merge` never
    // rises under a latched disposition; it falls when the chain's last member
    // drains. For a MISS disposition that fall is unreachable — it follows the
    // install whose tag write sets `stale_q` and bounces the attempt first — but
    // for a RESIDENT chaining disposition there is no install ahead of it and
    // the fall IS reachable, which is why the act tests the live answer and
    // BOUNCES rather than acting on a stale one (see the allocate).
    always_ff @(posedge clk) begin
        if (verdict_now) begin
            act_kind_q  <= dz_kind;
            act_merge_q <= ms_alloc_merge;
        end
    end

    always_ff @(posedge clk) begin
        if (verdict_now && (dz_stale || dz_pin_block)) begin
            cmd_reason_q <= dz_stale ? RSN_STALE : RSN_PINNED;
        end else if (attempt_bounce) begin
            cmd_reason_q <= RSN_STALE;
        end else if (attempt_retire) begin
            cmd_reason_q <= RSN_OK;
        end
    end

    // ---- the fill FSM -------------------------------------------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_q      <= F_IDLE;
            fill_warm_q <= 2'b00;
        end else begin
            fill_warm_q <= {fill_warm_q[0], (fill_q == F_PIN)};
            case (fill_q)
                F_IDLE: begin
                    if (fill_head_start) begin
                        fill_q <= F_DESC;
                    end
                end
                F_DESC: begin
                    if (ms_erd_valid_q) begin
                        fill_q      <= F_PIN;
                        fill_warm_q <= 2'b00;
                    end
                end
                // The FSM advances on the rank's LOAD, not on the array grant:
                // once a presentation is in the rank it is committed and must
                // not be re-requested, and the rank's own hold is what waits
                // for the port.
                F_PIN: begin
                    if (ld_fill) begin
                        fill_q <= F_INSTALL;
                    end
                end
                F_INSTALL: begin
                    if (install_done && !ld_pdrain) begin
                        fill_q <= F_PDRAIN;
                    end else if (install_done && ld_pdrain) begin
                        fill_q <= F_IDLE;
                    end
                end
                F_PDRAIN: begin
                    if (ld_pdrain) begin
                        fill_q <= F_IDLE;
                    end
                end
                default: begin
                    fill_q <= F_IDLE;
                end
            endcase
        end
    end

    // no-reset: the fill descriptor is read only while fill_q (reset) has left
    // F_IDLE, and it is loaded in full by the transition out of it.
    always_ff @(posedge clk) begin
        if ((fill_q == F_IDLE) && fill_head_start) begin
            fill_idx_q <= sk_head_idx_q;
        end
        if ((fill_q == F_DESC) && ms_erd_valid_q) begin
            fill_set_q <= ms_erd_line_addr_q[SET_W-1:0];
            fill_tag_q <= ms_erd_line_addr_q[LADR_W-1:SET_W];
        end
    end

    // ---- THE ARRAY COMMAND RANK ---------------------------------------------
    // Loaded by the arbitration, held while the array refuses, freed by the
    // grant. This is the boundary every P18 measurement priced: `l1_data_array`
    // sees flop outputs and nothing else.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ar_valid_q <= 1'b0;
        end else if (ld_any) begin
            ar_valid_q <= 1'b1;
        end else if (ar_grant) begin
            ar_valid_q <= 1'b0;
        end
    end

    // no-reset: every rank field is read only while ar_valid_q (reset) is set,
    // and each load writes the whole record.
    always_ff @(posedge clk) begin
        if (ld_any) begin
            ar_op_q           <= ld_op;
            ar_compose_only_q <= ld_compose_only;
            ar_size_q         <= ld_size;
            ar_signed_q       <= ld_signed;
            ar_mask_q         <= ld_mask;
            ar_row_q          <= ld_row;
            ar_off_q          <= ld_off;
            ar_tag_q          <= ld_tag;
            ar_src_q          <= ld_src;
            ar_rel_idx_q      <= ld_rel_idx;
            ar_last_q         <= ld_last;
            ar_line_q         <= ld_line;
        end
    end

    // The sticky half of the chain-growth verdict: it remembers a `chain_grew`
    // seen on any cycle the rank was waiting. The clear reads BOTH this and
    // the live `chain_grew`, so a growth on the grant cycle itself is covered
    // even though nothing could have registered it (Finding A's case).
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ar_grew_q <= 1'b0;
        end else if (ld_any) begin
            ar_grew_q <= 1'b0;
        end else if (chain_grew) begin
            ar_grew_q <= 1'b1;
        end
    end

    // The two-deep narrow history of merging allocates. It replaces a
    // LADR_W-wide line copy with IDX_W bits plus a valid, and it is what lets
    // the load's blind spot be closed a cycle later against a registered
    // index.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            alloc_link_q <= 2'b00;
        end else begin
            alloc_link_q <= {alloc_link_q[0], alloc_link_now};
        end
    end

    // no-reset: each history slot is read only while its own alloc_link_q bit
    // (reset) is set.
    always_ff @(posedge clk) begin
        alloc_tail_q <= {alloc_tail_q[0 +: IDX_W], ms_alloc_tail_idx};
    end

    // ---- THE PIN LEDGER COMMANDS --------------------------------------------
    // A set is registered off a FILL grant and a clear off a DRAIN grant; the
    // array's single command port grants at most one per cycle, so the two can
    // never be presented together (the ledger's same-set input contract is
    // discharged structurally, not by a comparator). Both key off the RANK's
    // grant, and both read the bookkeeping the rank captured at its load.
    //
    // THE CLEAR IS QUALIFIED ON BOTH CYCLES, AND THE LIVE TERM IS LOAD-BEARING.
    // `ar_grew_q` carries a growth seen on any cycle the rank was waiting, and
    // the live `chain_grew` carries one arriving on the grant cycle itself,
    // which nothing could have registered in time. A merging allocate is no
    // longer confined to the window before the chain's install — a RESIDENT
    // access with a live chain merges too (RESIDENCY IS NOT THE HIT CONDITION),
    // and its lookup runs entirely after the install, so it can land its
    // allocate on any cycle of the chain's life, the last member's drain GRANT
    // included. The live term is what covers that cycle. It costs one IDX_W
    // equality off two registers, for a bit whose failure mode is the data loss
    // the pin exists to prevent.
    //
    // THE CYCLE AFTER THE GRANT IS COVERED AT THE ALLOCATE INSTEAD. A release is
    // presented for one cycle before the file's valid bit falls, so at grant+1
    // the same-line scan still matches the departing tail while this clear is
    // already committed. No qualifier here can reach that cycle — the pulse is a
    // flop by then — so the allocate is held for it (AN ALLOCATE IS HELD FOR THE
    // CYCLE A CHAIN-CLOSING PIN CLEAR IS PRESENTED, at the allocate). The two
    // rules tile the whole window: every cycle up to and including the grant is
    // covered by a growth term, and the one cycle after it by the hold.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            pin_set_valid_q <= 1'b0;
            pin_clr_valid_q <= 1'b0;
        end else begin
            pin_set_valid_q <= grant_fill;
            pin_clr_valid_q <= grant_drain && ar_last_q
                               && !ar_grew_q && !chain_grew;
        end
    end

    // no-reset: each set index is read only while its own valid (reset) is set.
    always_ff @(posedge clk) begin
        if (grant_fill) begin
            pin_set_set_q <= ar_row_q;
        end
        if (grant_drain) begin
            pin_clr_set_q <= ar_line_q[SET_W-1:0];
        end
    end

    // ---- the MSHR release and the candidate-lag suppression -----------------
    // EVERY drain releases at grant+1, load and store alike. A store drain's
    // payload columns are still being read out of the metadata plane through
    // grant+3, and that outlives the release, but it cannot collide with a
    // reallocation's column write: the plane is column-banked per entry, the
    // replay reads column t-GRANT at cycle t, and a reallocating allocate at
    // cycle A writes column t-A-1, so a same-{index, column} coincidence needs
    // A = GRANT-1 — an allocate into an entry still valid at its own drain's
    // grant. See THE DRAINS in the header.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            ms_rel_valid_q   <= 1'b0;
            rel_prev_valid_q <= 1'b0;
        end else begin
            ms_rel_valid_q   <= grant_drain;
            rel_prev_valid_q <= ms_rel_valid_q;
        end
    end

    // no-reset: each index is read only while its own valid (reset) is set.
    always_ff @(posedge clk) begin
        if (grant_drain) begin
            ms_rel_idx_q <= ar_rel_idx_q;
        end
        if (ms_rel_valid_q) begin
            rel_prev_idx_q <= ms_rel_idx_q;
        end
    end

    // ---- the write-through record ------------------------------------------
    // Two slots, the transport's own write slot being the head; the tap's beats
    // are merged in place under their own byte enables (a later beat's byte
    // REPLACES an earlier one's — see the merge below) and the slot the run
    // targeted closes on the last one. See THE WRITE-THROUGH PATH in the header
    // for why there are two, why one accumulation is enough for both, and why
    // the gate cannot admit a run with no free slot.
    // THE RUN IS DELIMITED BY THE ARRAY, NOT COUNTED HERE. `tap_run_q` is a
    // first-beat detect — set by a run's first tap, cleared by its `tap_last`
    // — so no term here knows how many beats the array's walk takes and the
    // accumulate is correct for every walk length the port can run. It is the
    // RUN and not the GRANT that arms it, because with two records in flight a
    // successor's grant can land inside its predecessor's tap window (the
    // grants are N apart, the taps run to G+N+3) and would otherwise re-arm the
    // detect mid-run.
    // THE WRITE PATH IS RESERVED AT THE RANK'S LOAD, NOT AT THE GRANT. The two
    // are different cycles, and `wthru_free` is tested at the load — so a
    // reservation taken at the grant would leave the cycle in between open and
    // a third SCATTER would be loaded into the freed rank against a count that
    // had not yet risen. `scat_load` is that reservation; where it is HELD for
    // its first cycle is THE RESERVATION IS A CYCLE AHEAD OF THE LEDGER, below,
    // and both readers scan it there.
    logic scat_load;
    logic tap_first;
    logic acc_shadow;
    logic shift_now;

    assign scat_load  = ld_any && (ld_op == OP_SCATTER);
    assign tap_first  = ar_tap_valid_q && !tap_run_q;
    // THE TARGET IS CHOSEN AT THE RUN'S FIRST TAP AND HELD FOR THE RUN. The head
    // takes the run only when nothing is pending anywhere — that is what keeps
    // the hand-off in order — and the choice is latched because the head can
    // drain mid-run.
    assign acc_shadow = tap_first ? (mem_wr_req_valid_q || sh_hold_q)
                                  : acc_shadow_q;
    // The hand-off. It is a load enable on the head's flops and nothing else,
    // and it may fire on the very cycle a new run writes beat 0 into the shadow:
    // that edge moves the older record out and the younger record's first beat
    // in, which is the one cycle the "shadow holds, head clear" state exists.
    assign shift_now  = sh_hold_q && !mem_wr_req_valid_q;

    // THE RECORD LEDGER. A two-deep in-order queue of reserved records' line
    // addresses: pushed one edge after the SCATTER's rank load, popped at the
    // transport's accept, and read by nothing but the admission gate and the
    // §5.4 read hold. The pop shifts before the push, so a simultaneous accept
    // and reservation is the ordinary one-in-one-out case rather than a special
    // one.
    //
    // THE RESERVATION IS A CYCLE AHEAD OF THE LEDGER, AND NOTHING OBSERVES THE
    // GAP. The reservation is still TAKEN at the rank's load — that is the cycle
    // `wthru_free` is tested at, and moving it would re-open the hole the header
    // names — but what marks it for its first cycle is `wrec_pend_q`, not a
    // ledger entry. Both readers are extended to scan it: the gate counts it as
    // occupancy, and the read hold compares it against `ar_line_q`, which holds
    // the reserving command's line for exactly that cycle. So on every cycle,
    // the set of reservations the gate counts and the set of lines the hold
    // covers are the same sets they were when the push rode the load edge.
    //
    // WHAT IT BUYS is the ledger's D path: `ld_line` is the arbitration mux's
    // output and the array's combinational `cmd_stall` reaches it through the
    // load decision, so a push from it carried that whole leg into a register
    // bank the fitter places beside the alias comparators — P27's 9.201 ns
    // family. Pushing from `ar_line_q` makes the write flop-to-flop.
    //
    // THE PENDING BIT CANNOT BACK UP. Every cycle it is set, that cycle's edge
    // pushes it into the ledger, so a reservation on the very next load edge
    // finds it clear again — and the gate has already refused any load that
    // would make a third reservation outstanding, so the push always finds a
    // free slot.
    logic [1:0]          wrec_v_d;
    logic [2*LADR_W-1:0] wrec_line_d;

    always_comb begin
        wrec_v_d    = wrec_v_q;
        wrec_line_d = wrec_line_q;
        if (wr_accept) begin
            wrec_v_d    = {1'b0, wrec_v_q[1]};
            wrec_line_d = {{LADR_W{1'b0}}, wrec_line_q[LADR_W +: LADR_W]};
        end
        if (wrec_pend_q) begin
            if (!wrec_v_d[0]) begin
                wrec_v_d[0]                   = 1'b1;
                wrec_line_d[0 +: LADR_W]      = ar_line_q;
            end else begin
                wrec_v_d[1]                   = 1'b1;
                wrec_line_d[LADR_W +: LADR_W] = ar_line_q;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wrec_v_q    <= 2'b00;
            wrec_pend_q <= 1'b0;
        end else begin
            wrec_v_q    <= wrec_v_d;
            wrec_pend_q <= scat_load;
        end
    end

    // no-reset: each ledger line address is read only while its own valid bit
    // (reset) is set, and every push writes its slot in full.
    always_ff @(posedge clk) begin
        wrec_line_q <= wrec_line_d;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tap_run_q          <= 1'b0;
            sh_hold_q          <= 1'b0;
            mem_wr_req_valid_q <= 1'b0;
        end else begin
            if (ar_tap_valid_q) begin
                tap_run_q <= !ar_tap_last_q;
            end
            if (wr_accept) begin
                mem_wr_req_valid_q <= 1'b0;
            end
            if (shift_now) begin
                sh_hold_q          <= 1'b0;
                mem_wr_req_valid_q <= 1'b1;
            end
            // The run's close. A close into the head cannot coincide with a
            // hand-off (a run reaches the head only when the shadow is empty,
            // and only a close fills it), and a close into the shadow cannot
            // coincide with one either (the shadow was empty when the run took
            // it); the ordering below is what makes the record survive if
            // either ever did.
            if (ar_tap_valid_q && ar_tap_last_q) begin
                if (acc_shadow) begin
                    sh_hold_q          <= 1'b1;
                end else begin
                    mem_wr_req_valid_q <= 1'b1;
                end
            end
        end
    end

    // no-reset: the target latch is read only while tap_run_q (reset) is set,
    // and every run's first tap loads it.
    always_ff @(posedge clk) begin
        if (tap_first) begin
            acc_shadow_q <= acc_shadow;
        end
    end

    // THE MERGE IS BYTE-ENABLE-QUALIFIED, NOT AN OR — because the record must
    // AGREE with the array, not because any lane ordering picks a winner. Two
    // beats of one store can name the SAME byte (lanes 0..15 and 16..31 over
    // one 64-byte region is the ordinary shape), and §5.2 leaves that byte's
    // VALUE undefined unless every colliding lane wrote the same value, so
    // there is no value rule here to obey. What §5.3.2 requires is AGREEMENT:
    // the record and the line the same pass installed are two views of one
    // store, so L1 and external memory must hold the same byte at every
    // address — undefined bytes included. Undefined licenses any value; it
    // does not license the two views DIFFERING. The array's write port took
    // the later beat's byte (a later beat's enable overwrites an earlier one's
    // in the M10K), so the record replays that outcome: replace under byte
    // enables. A bitwise OR across beats would instead fabricate a byte the
    // port never wrote — 0xbd over 0x42 reads back as 0xff — and split the two
    // views apart. The per-byte AND-OR WITHIN a beat is the merge itself
    // (§5.3 *Write hit*) and arrives already resolved in the tap's products.
    // The ENABLES do OR: which bytes the store named is a union.
    //
    // THE LINE ADDRESS IS CAPTURED AT THE GRANT AND SPENT AT THE FIRST TAP.
    // With two records in flight a successor's SCATTER grant can land inside
    // its predecessor's tap window, so `wthru_addr_q` belongs to the run that
    // has not started rather than to the one accumulating: the address is
    // written into the target slot on the FIRST tap only, and by then the run
    // that owns it has taken it (the successor's grant is at least N >= 4
    // cycles behind, which is the first tap's own offset, and the flop still
    // reads the older value on the cycle the two coincide).
    //
    // no-reset: each record is read only while its own valid (head) or hold
    // (shadow) flag — both reset — is set, and every beat of a run writes the
    // slice its byte enables name.
    always_ff @(posedge clk) begin
        if (grant_scatter) begin
            wthru_addr_q <= ar_line_q;
        end
    end

    always_ff @(posedge clk) begin
        if (ar_tap_valid_q && !acc_shadow) begin
            for (int unsigned by = 0; by < LINE_BE_W; by++) begin
                if (ar_tap_be_q[by]) begin
                    mem_wr_req_data_q[by*8 +: 8] <= ar_tap_data_q[by*8 +: 8];
                end else if (!tap_run_q) begin
                    // A run's first beat clears what it does not name, so an
                    // unnamed byte is a defined zero under a clear enable
                    // rather than the previous record's residue.
                    mem_wr_req_data_q[by*8 +: 8] <= 8'h00;
                end
            end
            if (!tap_run_q) begin
                mem_wr_req_be_q   <= ar_tap_be_q;
                mem_wr_req_addr_q <= {wthru_addr_q, {BOFF_W{1'b0}}};
            end else begin
                mem_wr_req_be_q   <= mem_wr_req_be_q | ar_tap_be_q;
            end
        end else if (shift_now) begin
            // The hand-off, wholesale and combinational-free. It cannot collide
            // with the branch above: a run reaches the head only when the
            // shadow was empty at its first tap, and only a close fills the
            // shadow, so no cycle both accumulates into the head and hands one
            // over.
            mem_wr_req_data_q <= sh_data_q;
            mem_wr_req_be_q   <= sh_be_q;
            mem_wr_req_addr_q <= sh_addr_q;
        end
    end

    // The shadow, merged by exactly the same rule. Its record is read only by
    // the hand-off above.
    always_ff @(posedge clk) begin
        if (ar_tap_valid_q && acc_shadow) begin
            for (int unsigned by = 0; by < LINE_BE_W; by++) begin
                if (ar_tap_be_q[by]) begin
                    sh_data_q[by*8 +: 8] <= ar_tap_data_q[by*8 +: 8];
                end else if (!tap_run_q) begin
                    sh_data_q[by*8 +: 8] <= 8'h00;
                end
            end
            if (!tap_run_q) begin
                sh_be_q   <= ar_tap_be_q;
                sh_addr_q <= {wthru_addr_q, {BOFF_W{1'b0}}};
            end else begin
                sh_be_q   <= sh_be_q | ar_tap_be_q;
            end
        end
    end

    // ---- the gather-buffer writeback qualification --------------------------
    assign gb_valid_q = ar_out_valid_q && (ar_out_op_q == OP_GATHER);

    // ---- status -------------------------------------------------------------
    logic idle_now;
    // `wrec_pend_q` needs no term of its own here: it is set only on the edge
    // that loads the array command rank, so it can never stand while
    // `ar_valid_q` is clear.
    assign idle_now = !busy_q && !act_valid_q && !ar_valid_q
                      && (fill_q == F_IDLE)
                      && !sk_head_valid_q && (ms_active_q == '0)
                      && (wrec_v_q == 2'b00) && !mem_wr_req_valid_q
                      && !sh_hold_q && !ms_drain_valid_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st_idle_q  <= 1'b0;
            st_stall_q <= 4'b0000;
        end else begin
            st_idle_q     <= idle_now;
            // PORT_BUSY spans both halves of the two-cycle path: a hit that
            // wants the port and did not win the rank's load, and a hit that
            // holds the rank and is being refused by the array.
            st_stall_q[0] <= (act_needs_port && !ld_hit)
                             || (ar_valid_q && (ar_src_q == SRC_HIT)
                                 && ar_cmd_stall);
            st_stall_q[1] <= act_needs_alloc && ms_alloc_full;
            st_stall_q[2] <= act_store_port && !wthru_free;
            st_stall_q[3] <= cmd_valid_q && tg_cmd_stall;
        end
    end

    // ---- outputs this unit deliberately does not read -----------------------
    // Seven outputs of the siblings this unit legitimately never reads, sunk
    // rather than left dangling so the lint gate keeps its teeth everywhere
    // else — the `lsu_mem_if` idiom. Each with the reason it is not needed:
    //   `tg_lu_rtag_q`         the resident tag, `l1_tag_array`'s pin-stall
    //                          trace field; nothing here traces.
    //   `ms_erd_is_store_q`    a chain primary is always a load (§5.3), so the
    //   `ms_erd_secondary_q`   fill FSM already knows both answers.
    //   `ms_alloc_done_q`      the allocate cannot be refused once presented
    //   `ms_alloc_idx_q`       (`alloc_full` was tested), and the index is not
    //   `ms_alloc_secondary_q` needed: the read request is the MSHR's own, and
    //                          the merge outcome is `act_merge_q`.
    //   `mem_rd_resp_addr_q`   the line address comes from the MSHR entry read,
    //                          whose record is the authority; the metadata head
    //                          is popped as bookkeeping only.
    // `mem_rd_resp_id_q`'s low bits are sunk for the same reason — the id's
    // RANGE decides the pop, and the index within it names nothing here.
    logic unused_sink;
    assign unused_sink = (|tg_lu_rtag_q) && ms_erd_is_store_q
                         && ms_erd_secondary_q && ms_alloc_done_q
                         && ms_alloc_secondary_q && (|ms_alloc_idx_q)
                         && (|mem_rd_resp_addr_q)
                         && (|mem_rd_resp_id_q[IDX_W-1:0]);

endmodule
