// lsu_coalescer — the COALESCING UNIT (spec §5.2, §5.2.1's claim gate,
// §5.3.3's coalescing↔cache boundary). It stands between the address-generation
// FIFO and the L1 data cache and answers one question per line request:
// "which 128-byte line does this warp touch next, and which of its lanes ride
// that line?"
//
// It holds TWO SYMMETRIC ENTRY SLOTS, A and B. A slot owns everything one FIFO
// entry needs and nothing else:
//
//   THE WORKING REGISTER   one warp's 32 addresses, in flops, unloaded from the
//                          FIFO eight lanes per beat over four beats. This is
//                          the sim's `current_entry_`, and it is the ONLY copy
//                          of that warp's address vector. The matching 32 STORE
//                          WORDS are not flops at all: they live as four
//                          eight-lane rows of one LUTRAM bank shared by the two
//                          slots (THE STORE WORDS ARE A BEAT BUS below), written
//                          by the same unload beats.
//   THE RESIDUAL MASK      the lanes of that warp not yet serviced, seeded from
//                          the entry's ACTIVE mask (§2.6) at unload and cleared
//                          per retired line request.
//   THE PRESENTATION       the slot's own {line address, lane mask} pair, plus
//                          its latched meta. The registered command slot
//                          §5.3.3 requires on the cache's client face is a 2:1
//                          selection between the two slots' halves; the cache
//                          keeps no copy of it.
//
// Sim mirror: `CoalescingUnit` (sim/src/timing/coalescing_unit.cpp). Its
// `leader_match_mask()` is the single source of truth for the GROUPING this
// unit must reproduce — one election here is one iteration of that function.
// The sim resolves an entry pull, a claim and a line request inside one tick;
// here each is a cycle with a published schedule, and the divergences that
// follow from that are enumerated below rather than absorbed.
//
// ---------------------------------------------------------------------
// THE TWO ROLES, AND WHY TWO SLOTS EXIST AT ALL
//
// The cache's client face accepts a port-consuming command about every six
// cycles. A single-slot unit cannot fill that: an entry's unload, election and
// presentation are strictly after the previous entry's final outcome, so the
// turnaround stacks on top of the attempt window instead of hiding under it.
// The second slot exists to run entry k+1's FIFO unload and its FIRST election
// underneath entry k's attempt, so the successor is already elected and parked
// when the seat frees.
//
// The two slots are identical hardware. What differs is the ROLE each holds at
// a given cycle, and there is exactly one of each:
//
//   SENIOR   the slot holding the OLDER entry, and the sole owner of the cache
//            client face. Everything on that face — PRESENT/WAIT, the
//            valid/retry/outcome protocol, the re-elections a multi-group entry
//            needs — is the senior slot's alone, run on the senior's own
//            registers, and `cmd_tag_q` carries the SENIOR slot's warp.
//   JUNIOR   the slot holding the YOUNGER entry. It owns the unload path (the
//            FIFO heads are one shared resource, so only one slot unloads at a
//            time), runs its own ELECT/MATCH as soon as its working register is
//            complete, and then PARKS at READY. It never presents before the
//            senior's final retire: line requests must issue in FIFO ENTRY
//            ORDER, and the seat is what enforces that.
//
// The seat hands over on the senior's final retire. A junior sitting in MATCH
// on that very cycle — or already parked in READY — raises valid on the
// following cycle, which is what makes the steady-state cadence the cache's own
// six rather than six plus a turnaround.
//
// STEADY STATE, with C = the senior entry k's acceptance cycle (single-group
// entries, hits, distinct warps): entry k+1's start decision fires on k−1's
// final-retire cycle C−1, its unload beats run C..C+3, its ELECT is C+4, its
// MATCH is C+5 — which is entry k's outcome cycle — and it presents and is
// accepted at C+6. Accept-to-accept cadence 6. Cold start and the single-entry
// case are the serial schedule: BEATS+2 from the first unload cycle to a
// standing valid (K1).
//
// ---------------------------------------------------------------------
// THE START GATE
//
// Evaluated when the fill-target slot is EMPTY — or is FREEING on this cycle's
// final retire — and the unload path is idle:
//
//   start = mh_valid_q
//         && !(!mh_is_store_q && &gb_busy_q[mh_warp_q's ENTRIES-bit slice])
//         && !(mh_warp_q == any occupied slot's latched warp)   // §5.2
//
// The decision may fire COMBINATIONALLY on the freeing slot's final-retire
// cycle. That costs no illegal path — `retire_now` is computed from registered
// inputs (`cmd_done_q` / `cmd_retry_q`) and registered slot state — and the
// steady-state schedule needs it: the successor's first unload beat has to land
// on the cycle after the predecessor's outcome, not two cycles after.
//
// THE GATHER TERM IS "THE WARP'S ENTRY SET IS FULL" (§5.2.1). Each warp owns
// ENTRIES gather buffers, so what blocks a load is not one busy bit but an
// exhausted set: an AND of the warp's ENTRIES busy bits, taken behind the same
// warp-indexed select the single-bit form used. Same mux depth class — the
// select now hands out an ENTRIES-bit slice instead of one bit, and the AND is
// one LUT behind it. IT IS BELT AND BRACES once §4.3's per-warp
// LSU-outstanding issue gate exists (a warp cannot present more global loads
// than it has entries), but §5.2.1 states the structural hazard HERE, so it is
// implemented here exactly, not assumed away.
//
// THE SAME-WARP TERM IS LOAD-BEARING TWICE.
//   §5.2 BLOCKING PER WARP. One warp's transactions complete before that warp's
//   next entry starts. A single-slot unit got that structurally; two slots must
//   state it, and it applies to STORES exactly as it does to loads — the gather
//   hazard covers only loads.
//   THE `gb_busy_q` REGISTERED-LAG RACE, RE-DERIVED FOR ENTRY SETS. A claim is
//   visible in `gb_busy_q` only the cycle AFTER `gcl_valid_q` pulses, so a gate
//   read inside that window sees the claimed ENTRY still free and can therefore
//   read the warp's set as NOT FULL when it is about to be one entry fuller.
//   The closure is the same one, stated for entries: the only claim that can be
//   in the window is one this unit fired itself one cycle earlier, from a slot
//   that is in ELECT and therefore OCCUPIED — so the warp that claim belongs to
//   is same-warp-blocked whatever `gb_busy_q` says, and the stale set-not-full
//   answer cannot admit anything. In the other direction the lag can only hold
//   a bit HIGH a cycle longer (a release is seen late), which delays a start
//   rather than admitting one. The FREE-ENTRY CHOICE below rests on the same
//   window from the other end: it is made at the unload's last beat, at least
//   BEATS cycles after the start decision, and no claim of this warp's can have
//   landed in between for exactly the reason above.
//
// A FREEING SLOT IS NOT AN OCCUPIED ONE for either term: its last line request
// retired on this very cycle, so §5.2's "completes all transactions" is
// satisfied and its successor — same warp or not — may start here.
//
// THE VACANCY THIS GATE READS IS `slot_open`, NOT `slot_vacant`: EMPTY, or
// freeing on THIS CYCLE'S FINAL RETIRE, and deliberately not the other freeing
// case (a seed-empty unload). The two differ only while a slot is in SL_UNLOAD,
// and every term above is ANDed with `unload_idle`, which is false exactly
// then — so the omission cannot admit or refuse anything the full vacancy
// would not. What it buys is the meta head's 32-input `seed_empty` reduction,
// which is where that arm comes from: out of the gate's cone and off the
// admission's path to the state register. `slot_vacant` survives for the one
// consumer that must see both arms, the idle status flop.
//
// ---------------------------------------------------------------------
// THE ELECTION, AND WHY THE WIDE PINS DO NOT MOVE WITH IT
//
// §5.2's minimum-line-request rule, as three steps over ONE SLOT's working
// register and residual, cut into TWO CYCLES at the leader's line address:
//
//   SEED EDGE (the edge that ENTERS elect, not a cycle of its own)
//   1. LEADER      the lowest set residual lane — a priority encode over a
//                  residual mask alone, so lowest-index leadership is a
//                  property of the formula rather than of a sweep direction.
//                  It is REGISTERED in the slot's `leader_oh_q`, and the encode
//                  reads the mask the group about to be elected will be matched
//                  against: `residual_d`, the residual's own next value, at the
//                  edge that loads the residual. The invariant is therefore
//                  narrower than "the encode of `residual_q`" — it is
//                  `leader_oh_q == priority_encode(the residual the ELECT cycle
//                  that reads it belongs to)`, and THE SHADOW ELECTION below is
//                  the second producer of that value. 32 flops and no cycle at
//                  all.
//                  THE ARMS ARE ENCODED IN PARALLEL AND SELECTED AT THE TAIL.
//                  Three mutually exclusive masks reach this register — an
//                  unload's seed (`mh_mask_q`, no fold), a shadow seed or
//                  fallback retire (`residual_q & ~mask_q`), and a promote's
//                  re-seed (that value less the promoted group) — and each owns
//                  its OWN fold and its OWN 32-lane encode, with a single rank
//                  of 2:1s selecting between the encoded one-hots at the D
//                  input. Selecting the MASK instead would put a select rank,
//                  and the promote's own deep control term, in series ahead of
//                  the prefix-zero network; see TIMING POSTURE for the
//                  measurement that settled it.
//   ELECT CYCLE
//   2. LEADER LINE the leader's line address (`addr[ADDR_W-1:OFF_W]`), selected
//                  by AND-ORing that slot's address columns against its
//                  REGISTERED one-hot: LINE_ADDR_W one-bit reductions, not a
//                  25-bit 32:1 mux. REGISTERED, into the slot's `line_addr_q`,
//                  which doubles as the leader-line register for the next cycle.
//   MATCH CYCLE
//   3. MATCH       every residual lane of that slot whose line address EQUALS
//                  its REGISTERED leader line — 32 parallel equality compares, a
//                  1-to-N broadcast, never associative matching (§5.2 says so
//                  outright) — ANDed with the residual into the slot's `mask_q`.
//
// A slot's residual is SETTLED across its own ELECT/MATCH pair: it moves only at
// that slot's seeding edge and at that slot's retire outcome, never inside the
// pair, so no outcome pin appears anywhere in the election cone. The leader
// one-hot is settled for the same reason and over the same window. The other
// slot's election is a disjoint copy reading disjoint registers, so the two run
// concurrently with no interlock at all.
//
// That same settling is what the SHADOW ELECTION below rests on, over a much
// longer window: from a slot's MATCH edge to that group's outcome, `residual_q`
// AND `mask_q` are both fixed, so `residual_q & ~mask_q` — the residual the NEXT
// group is elected from — is stable for the entire attempt.
//
// THE ELECTION IS DUPLICATED, NOT MUXED. Each slot has its own leader-column
// AND-OR and its own 32-lane compare bank, reading its own working register and
// writing its own line and mask registers. Sharing one election between the
// slots would put a 2:1 selection of 32 addresses at the head of both cones —
// the two widest cones in the unit (below) — to save logic that is already
// small next to the working registers themselves. Area doubles; no cone gains a
// level.
//
// Only {line address, lane mask, valid} change between one warp's line
// requests. The PER-LANE BYTE OFFSETS are driven for ALL 32 lanes straight out
// of the SENIOR slot's working register and are WARP-CONSTANT for the whole
// entry: the cache reads only the lanes named by `cmd_mask_q`, so the lanes
// belonging to some other group of the same warp are ignored rather than wrong.
// The STORE WORDS are warp-constant in exactly the same sense but travel one
// eight-lane beat at a time (below). Together that is what keeps a per-request
// packing register — ~1 K flops per slot — out of this design entirely.
//
// ---------------------------------------------------------------------
// THE SHADOW ELECTION — THE NEXT GROUP IS ALREADY ELECTED WHEN THE OUTCOME LANDS
//
// A multi-group entry's line-to-line recurrence is the CACHE'S, not the
// election's: six cycles for a granted attempt, five for one that only
// allocates. The election is what would otherwise set it — a retire commits the
// residual on the outcome edge and an ELECT/MATCH pair follows, standing the
// successor at OUTCOME+3 for a group cadence of eight — so the pair is moved OFF
// the outcome and run in the SHADOW of the predecessor's attempt, where the
// hardware is idle anyway.
//
// WHAT MAKES IT SOUND. Two facts, both from THE ELECTION above:
//   - `residual_q & ~mask_q` is settled from the slot's MATCH edge through its
//     outcome, so the next group's election reads a mask that cannot move under
//     it however long the attempt runs, and however many times it BOUNCES.
//   - `leader_oh_q` is architecturally DEAD after the slot's MATCH edge — the
//     ELECT cycle that reads it has already run, and a retry re-presents without
//     re-electing — so it is REUSED as the shadow one-hot rather than duplicated.
//
// THE CHAIN, per slot, as a four-state walk (`sh_state_q`) beside the slot's own:
//
//   SH_SEED   armed at the slot's MATCH edge, run on the cycle after it. The
//             edge that ends it writes `leader_oh_q` with the priority encode of
//             `residual_q & ~mask_q` — the SAME arm the fallback retire elects
//             from, the same two registered operands and the same one AND-NOT.
//             It is a cycle later than the MATCH edge on purpose: seeding ON
//             that edge would have to encode the MATCH cone's combinational
//             output, putting a 32-bit priority encode in series with the
//             binding 5.55 ns compare bank (TIMING POSTURE below). One cycle of
//             a window that has four to spare is the cheaper side of that trade.
//             THE SAME EDGE WRITES THE LAST-GROUP BIT, for the same reason and
//             off the same two registers — see THE LAST-GROUP BIT below.
//   SH_ELECT  the committed ELECT cone — `leader_oh_q` AND-ORed against this
//             slot's address columns — run on a cycle it is idle, its result
//             REGISTERED into `shadow_line_q` instead of `line_addr_q`.
//             DESTINATION STEERING ONLY: no mux appears at the cone's head, and
//             the two destinations are never enabled on the same cycle (SL_ELECT
//             is entered only from the two events that clear this chain).
//   SH_MATCH  a SECOND 32-lane compare bank, reading `shadow_line_q` against the
//             same working register and ANDing `residual_q & ~mask_q` in, into
//             `shadow_mask_q`. Duplicated rather than muxed for exactly the
//             reason the per-slot elections are: a 2:1 on the committed bank's
//             25-bit line broadcast would put a level on the unit's binding
//             cone. Area instead of depth.
//   SH_VALID  the pair stands. It is CONSUMED only on a retire whose residual
//             has lanes left; a retry leaves the whole chain untouched, which is
//             what makes a bounce cost nothing here either.
//
// THE OUTCOME EDGE, on a retire with lanes left (the PROMOTE): `line_addr_q` and
// `mask_q` take the shadow pair, `residual_q` takes `residual_q & ~mask_q`, and
// `leader_oh_q` is re-seeded for the group AFTER next — the encode of
// `residual_q & ~mask_q & ~shadow_mask_q`, since the group being promoted is
// `shadow_mask_q`. The presentation loads are a 2:1 on the registers' D inputs,
// off both measured cones; the re-seed is that arm's OWN parallel encode (THE
// ARMS ARE ENCODED IN PARALLEL above), so its extra AND-NOT lengthens nothing
// but its own fold. The same edge restates the last-group bit for the promoted
// group, whose successor residual is exactly that arm's mask. The slot goes straight
// from WAIT to PRESENT and `cmd_valid_q` rises at OUTCOME+1 — the same face
// shape the retry path already exercises, so the client protocol gains no new
// form. The chain restarts at SH_ELECT rather than SH_SEED, because that outcome
// edge WAS the seed edge.
//
// THE FALLBACK IS REACHABLE AND STAYS REACHABLE. If the outcome lands before the
// pair is standing, the retire walks the committed ELECT/MATCH pair exactly as
// before and re-presents at OUTCOME+3. The schedule argument for why that is the
// exception rather than the rule:
//
//   - THE STEADY CASE. A promoted group is presented at OUTCOME+1 and, with the
//     seat held and the cache free, accepted there. `lsu_l1` retires an attempt
//     at its MSHR allocate (accepted C+3, outcome C+4) or at its array grant
//     (C+4, outcome C+5), so the next outcome is at OUTCOME+5 at the very
//     earliest while the restarted chain stands at OUTCOME+3. Two cycles spare.
//   - THE FIRST GROUP OF AN ENTRY. Its chain is armed at the committed MATCH
//     edge M, so it stands at M+4; the group presents at M+1, is accepted at
//     M+1 at the earliest, and its earliest retire outcome is M+5. One cycle
//     spare.
//   - A RETRIED attempt only lengthens the window (its bounce publishes at C+3
//     and re-presents at C+4), and a refusal before acceptance lengthens it
//     further. Both move the outcome later, never earlier.
//
// SINGLE-GROUP ENTRIES need none of this: `residual_q & ~mask_q` is empty, the
// promote condition tests it, and the retire ends the entry exactly as it always
// did. The chain still walks on that empty mask and lands a zero pair, which no
// cycle reads. SEAT HANDOVER is likewise untouched — the shadows are per-slot
// state elected from per-slot registers, and the junior's chain runs under the
// senior's attempt on the junior's own copy.
//
// ---------------------------------------------------------------------
// THE LAST-GROUP BIT — THE RETIRE'S RESIDUAL TEST, READ OFF A FLOP
//
// "Does this retire end the entry?" is `residual_q & ~mask_q == 0`, a 32-input
// reduction over two of the slot's registers — two LUT ranks — and it is the
// HEAD of the widest fan-out in the unit: the seat handover, the start gate's
// vacancy, the promote decision, the state decode and the entry-retire pulse
// all hang off it. Left combinational it puts those two ranks in front of
// every one of them.
//
// It is registered instead, in `last_group_q`, and the invariant is
//
//     last_group_q[s] == ((residual_q[s] & ~mask_q[s]) == 0)
//
// on every cycle `retire_now_s[s]` can be asserted. Two edges maintain it, and
// both are edges the shadow chain already runs:
//
//   THE SHADOW SEED (the cycle after this slot's MATCH). `residual_q` and
//   `mask_q` are settled from that MATCH edge through the group's outcome (THE
//   ELECTION), so the test taken there is the test the outcome would take. It
//   reads the same two registers the shadow seed's own encode reads, so it adds
//   a reduction beside that cone rather than inside any other.
//   THE PROMOTE. That edge installs a new pair — `residual_q` takes
//   `residual_q & ~mask_q` and `mask_q` takes `shadow_mask_q` — so the test
//   restates as `shadow_residual == 0`, the same registered expression the
//   promote's own seed arm folds.
//
// SETTLED BEFORE EVERY RETIRE, by the schedule rather than by luck. A slot
// reaches SL_WAIT only through SL_MATCH (its shadow seed runs at MATCH+1, and
// the earliest acceptance puts SL_WAIT at MATCH+2), through a RETRY (which
// disturbs neither register, so the bit stands), or through a PROMOTE (which
// writes it on the outcome edge itself, one cycle before the slot can present
// again). A fallback retire re-walks ELECT/MATCH and gets a fresh shadow seed at
// OUTCOME+3, two cycles before the earliest next outcome. Every path writes the
// bit at least one edge before the first cycle that can read it.
//
// ---------------------------------------------------------------------
// THE STORE WORDS ARE A BEAT BUS, NOT A WIDE PIN
//
// Every consumer of a store's payload is beat-cadenced: the cache's lane<->line
// port reads one eight-lane PHASE GROUP per beat, in ascending phase order, at
// least one beat per phase (§5.3's normative walk). So the payload does not need
// a 1,024-bit pin, a 1,024-bit flop half per slot, or the 1,024-ALUT seat select
// that would sit between them. It needs one 256-bit row per cycle, on time.
//
// THE STORAGE. One `prim_ram_mlab` of {slot, beat} = SLOTS*BEATS rows x
// BEAT_LANES*WORD_W bits. An unload beat writes row {filling slot,
// `beat_cnt_q`} — the same edge, the same enable and the same source slice that
// used to load the flop half. Nothing else writes it.
//
// THE PIN. `cmd_wbeat_q` is the bank's ASYNCHRONOUS read at the REGISTERED
// address {slot, `dptr_q`}: a combinational LUTRAM lookup of a registered index,
// captured in the consumer's flops, adding no cycle (prim_ram_mlab artifact 4).
// While a command is presented and until its grant `dptr_q` is 0, so BEAT 0
// STANDS ON THE PIN WITH THE COMMAND — the payload's form of the fields-held
// rule above.
//
// THE WALK. `cmd_dtake` is the cache's one-cycle pulse marking the cycle a
// store's payload becomes consumable: its array grant, or its chained-miss
// allocate. On the edge that ends that cycle `dptr_q` starts walking 1, 2, 3 and
// then returns to 0, so payload beat p stands during cycle dtake+p and the
// cache's record fills one row per cycle with no per-beat handshake. A command
// that BOUNCES takes no dtake, the pointer never moves, and beat 0 is still
// standing for the re-presentation. A multi-group entry restreams rows 0..BEATS-1
// at each group's grant; the rows are warp-constant, so every group sees the
// same four.
//
// `dsel_q` IS LATCHED AT THE DTAKE, NOT READ LIVE. The attempt that ends the
// entry hands the seat over two cycles into the burst, so a live `senior_sel_q`
// in the read address would switch the stream to the other slot mid-payload. The
// address's slot bit is therefore a 2:1 between the SEAT (while no burst runs,
// which is what puts the presented command's beat 0 on the pin) and `dsel_q`,
// the seat captured at the dtake edge (for the burst's duration).
//
// THE WRAPPER'S SAME-ADDRESS PROHIBITION IS DISCHARGED STRUCTURALLY, in the two
// windows where a read and a write coexist:
//   - STEADY STATE. The standing read is the SENIOR slot's while the unload
//     writes the JUNIOR's — the slot bit differs, so the addresses cannot
//     collide whatever the rows are.
//   - THE FREED-SLOT REFILL. A senior that retires its last group frees its slot
//     on the outcome cycle, one cycle INTO the burst, and the same cycle's start
//     gate may refill it. The outcome lands one cycle after the dtake, so the
//     earliest refill beat writes row 0 while the burst is already reading row
//     2 — the read runs two rows ahead of the write for the cycles the two
//     windows overlap, so no cycle names one row twice.
//
// ---------------------------------------------------------------------
// THE CLIENT-FACE PROTOCOL, AS A REGISTERED PRODUCER CAN ACTUALLY DRIVE IT
//
// `lsu_l1`'s client face has two distinct events and the producer must separate
// them, because they are three or more cycles apart:
//
//   ACCEPTANCE   `cmd_valid_q && !cmd_stall`. This is exactly the cache's
//                internal `lu_accept` (`cmd_stall = busy_q || tg_cmd_stall`,
//                `lu_accept = cmd_valid_q && !busy_q && !tg_cmd_stall`), so the
//                producer can read it same-cycle and it cannot disagree.
//   OUTCOME      `cmd_done_q`, one registered pulse, with `cmd_retry_q`
//                distinguishing "re-present the SAME command" (LINE_PINNED /
//                TAG_STALE) from "retired".
//
// VALID FALLS AT ACCEPTANCE + 1; THE FIELDS DO NOT. `cmd_stall` is asserted for
// the whole attempt window and falls again on the OUTCOME cycle — and on that
// cycle the cache's `busy_q` has already cleared, so a `cmd_valid_q` still
// standing there would be accepted a SECOND time. A registered producer learns
// of the outcome on the cycle it happens and can only change pins for the cycle
// after, so holding valid through the window is not an option it has: this unit
// drops `cmd_valid_q` the cycle after acceptance and holds every DATA field
// unchanged until the outcome is known. That is safe against everything the
// cache reads from the slot after acceptance — the tag lookup at N, the MSHR's
// allocate meta, and the array command rank's load all read the FIELDS, while
// `cmd_valid_q` itself is masked by the cache's own `busy_q` for the entire
// window. This section is the CANONICAL producer-side statement of the
// two-clock protocol; `lsu_l1`'s THE CLIENT FACE IS MEMORYLESS states the
// consumer's side of the same shape.
//
// HOLDING THE FIELDS IS A PER-SLOT PROPERTY, and the seat is what carries it to
// the pins. The senior's own line, mask and meta registers are untouched from
// its MATCH edge through its outcome — its election is not running, and the
// JUNIOR's election writes only the junior's registers, which the seat select
// is not pointing at. The seat hands over on the retire outcome edge, one cycle
// AFTER the last cycle the cache may read the retiring command's fields.
//
// Neither outcome presents ON the outcome cycle, and both then re-raise valid at
// OUTCOME+1 — for different reasons that reach the same face shape. A RETRY
// re-presents with the presentation registers deliberately untouched: nothing is
// re-elected. A RETIRE with lanes left PROMOTES the shadow pair its attempt
// window already elected (THE SHADOW ELECTION above), so the registers move on
// the outcome edge and the successor stands the next cycle; only if that pair is
// not yet standing does the retire fall back to walking the SENIOR's own
// ELECT/MATCH pair and re-present at OUTCOME+3. A retire with an empty residual
// ends the entry and hands the seat over instead.
//
// WHAT THE CACHE SNAPSHOTS, AND WHEN. Holding the fields to the outcome is not
// belt and braces: `lsu_l1` copies the whole wide record into the MSHR at its
// ALLOCATE and into the array's operand record at its GRANT, both strictly
// inside the attempt window, and replays those copies cycles later. A producer
// that moved its pins before the outcome would corrupt a drain that has not
// happened yet.
//
// ---------------------------------------------------------------------
// THE FLOW, PER SLOT
//
//   EMPTY    The slot is available. It takes the FIFO's meta head when the
//            start gate above passes — including on the cycle the slot is
//            freeing, which is the overlap the cadence rests on. §5.2.1's
//            structural hazard is tested HERE, before the entry is touched,
//            which is what keeps a blocked load OCCUPYING THE FIFO exactly as
//            the sim's claim-before-pop does: `CoalescingUnit::evaluate` returns
//            without popping while `gather_file_.current_busy(warp)`, counting
//            the cycle as `gather_buffer_stall_cycles`. A fully inactive LOAD
//            waits on the gate too even though it will never claim — again the
//            sim's behavior, which tests the direction before it knows the mask.
//   UNLOAD   BEATS cycles, one `bh_pop` each, filling this slot's working
//            register eight lanes at a time; `mh_pop` rides the last beat, which
//            is also where this slot's meta is latched, its residual is seeded
//            from `mh_mask_q`, and a LOAD's gather claim is armed — stores claim
//            nothing, and an `x0`-destination load STILL claims, because
//            §5.2.1's drop rule executes at the gather file, on completion, not
//            here. The last beat is the one event that happens exactly once per
//            entry, which is why the claim hangs off it rather than off an
//            election cycle. A FULLY INACTIVE entry (seed == 0, a divergent op
//            with no live lane) completes right here: no line request, no gather
//            claim, the slot frees, and the entry-retire pulse below publishes
//            it — WHATEVER ITS DIRECTION, since a load that armed no claim has
//            no writeback to be retired by either. §5.2's residual seed is what
//            makes that fall out rather than needing a special case downstream
//            (the pulse aside). Only one slot
//            unloads at a time — the FIFO heads are one resource — so the start
//            gate is closed for the whole of this state.
//   ELECT    AND-OR this slot's leader line out of its working register, against
//            the one-hot registered on the edge that entered this cycle, and
//            register the result. The working register is complete only at the
//            unload's closing edge, so the first election cannot start before
//            this cycle; every later one is entered from this slot's retire.
//            `gcl_valid_q` stands here on the first.
//   MATCH    Compare all 32 of this slot's lanes against its registered leader
//            line and register the group mask. If the seat is this slot's on the
//            next cycle, valid rises with it.
//   READY    The group is elected and parked, waiting for the seat. Reachable
//            only by a JUNIOR: a senior in MATCH always holds the seat on the
//            next cycle, so it goes straight to PRESENT.
//   PRESENT  The slot holds the cache face and its valid stands until
//            acceptance.
//   WAIT     The slot's valid is down, its fields held, until the outcome.
//            Retire clears the matched lanes from this slot's residual and goes
//            straight back to PRESENT on the shadow pair elected under this
//            attempt, or — if that pair is not yet standing — re-enters ELECT
//            for what remains. Retry re-presents the identical group with no
//            election at all and leaves the shadow chain alone. An empty
//            residual ends the entry: the slot frees, the seat hands over, a
//            STORE publishes its entry-retire pulse (a load's writeback is its
//            own observable), and the same cycle's start gate may refill this
//            slot.
//
// THE SEAT, AS A REGISTER. `senior_sel_q` names the slot that owns the cache
// face. It hands over on the senior's free — a retire with an empty residual,
// or a seed-empty unload — and it is re-pointed at an admitted slot whenever
// that slot becomes the SOLE occupant, which is the only way an entry can be
// the oldest without inheriting the seat. Because admissions happen in FIFO
// order and the seat only ever moves to the other slot or to a sole occupant,
// `senior_sel_q` names an occupied slot whenever either slot is occupied, and
// it names the OLDER one whenever both are.
//
// ---------------------------------------------------------------------
// THE CLAIM AND THE TAG ARE DIFFERENT SLOTS' FIELDS
//
// Two faces read a warp id, and with entries overlapping they read DIFFERENT
// entries' warp ids on the same cycle:
//
//   THE CLAIM (`gcl_warp_q` / `gcl_entry_q` / `gcl_dest_q` / `gcl_mask_q`)
//   belongs to the FILLING slot. `gcl_valid_q` pulses the cycle after that
//   slot's last unload beat, so the claim face selects by `claim_sel_q`, a bit
//   written at exactly that edge. `gcl_mask_q` is that slot's residual, which
//   at the pulse holds the untouched seed — the load completes when exactly
//   these lanes have landed, and no lane can have been cleared yet because the
//   entry's first line request has not been accepted.
//   THE TAG (`cmd_tag_q`) belongs to the PRESENTING slot, and selects by
//   `senior_sel_q` with everything else on the cache face.
//
// Per-slot warp, ENTRY and destination registers serve both; the two faces
// select from them independently.
//
// THE ENTRY IS CHOSEN ONCE, AT THE UNLOAD'S LAST BEAT, AND LATCHED PER SLOT.
// That beat is the one event that happens exactly once per entry — the same
// reason the claim itself hangs off it — and at that edge the warp's busy slice
// is settled (THE START GATE's lag argument). The choice is the LOWEST FREE
// ENTRY of the claiming warp's slice: `~gb_busy_q[warp slice]` through the same
// flat priority-encode idiom the leader election uses, four bits wide instead
// of thirty-two, landing in `meta_entry_q[slot]`. A STORE latches it too and
// never uses it — it claims nothing — which keeps the write unconditional and
// the field defined.
//
// THE TAG CONVENTION (shared verbatim with `lsu_gather_file`'s header; a change
// to one is a change to both):
//
//     tag[WARP_W-1:0]          the claiming WARP
//     tag[WARP_W +: ENTRY_W]   the claimed ENTRY within that warp
//     tag[CLIENT_TAG_W-1 : WARP_W+ENTRY_W]   zero; read by neither unit
//
// The cache treats the tag as opaque and echoes it on the gather writeback
// (`wb_tag_q`), where the gather file unpacks both fields to name the buffer
// row — so carrying the entry cost the L1 and its MSHR file nothing. Everything
// else the writeback needs — destination register, expected mask — is latched
// at the CLAIM instead of riding the tag, which is what keeps the tag this
// narrow. The presented command's entry field and the claim's are the SAME
// latched register, so a fill can never reach a row the claim did not arm.
//
// ---------------------------------------------------------------------
// THE ENTRY-RETIRE PULSE — THE COMPLETION AN ENTRY WITH NO GATHER OBSERVABLE
// OTHERWISE HAS NONE OF
//
// A LOAD WITH LIVE LANES announces itself twice: the §5.2.1 claim on the way in,
// and the gather file's writeback on the way out. The entries that do NEITHER
// are the ones this face exists for, and there are two kinds:
//
//   EVERY STORE          it claims nothing and writes back nothing, so no other
//                        structure ever names it again.
//   A SEED-EMPTY LOAD    a divergent load with no live lane (§2.6) completes at
//                        its unload with no claim armed at all, so it has no
//                        writeback either — and a counter waiting for one would
//                        leak a budget slot per such entry, permanently.
//
// `eret_valid_q` / `eret_warp_q` are the observable: one REGISTERED cycle naming
// the warp whose entry has just completed WITH NO GATHER-FILE OBSERVABLE,
// published on the edge the entry completes. §4.3's per-warp LSU-outstanding
// issue gate counts these pulses against its own issues; the gather writeback
// (and the §5.2.1 `x0` drop) retires everything else, and the two partition the
// entries exactly once each. The timing model publishes the identical event set
// (`CoalescingUnit::retire_entry`), so the counters cannot disagree.
//
// Three edges publish it, and all three are already computed here:
//
//   THE STORE FINAL RETIRE the slot's last group retires with an empty residual,
//                      so the slot frees. The direction and the warp come from
//                      that slot's LATCHED meta. A LOAD's final retire publishes
//                      NOTHING — its writeback is the observable.
//   THE SEED-EMPTY UNLOAD, EITHER DIRECTION  a fully inactive entry completes at
//                      its last unload beat, before any meta has been latched —
//                      so this case reads the FIFO's meta HEAD, which is still
//                      the entry's own on that cycle. The direction does not
//                      enter: a seed-empty load claimed nothing either.
//
// THE RETIRE AND THE UNLOAD EDGES CAN COINCIDE (one slot retiring while the
// other's inactive entry closes its unload), and one pulse cannot name two
// warps, so the seed-empty half is held one cycle in a single pending register.
//
// THAT REGISTER CANNOT BE OVERRUN, and the argument is a SCHEDULE one that the
// widened event set leaves untouched — widening removed a direction test from
// the seed arm and added no edge, since `seed_free` was always computed for both
// directions. A pending warp is lost only if the cycle AFTER a shared edge T
// carries another event of either kind (a retire hit would overwrite the pending
// register, a seed hit would clear it). Both slots are free at T — one retired,
// one closed its unload — so:
//
//   THE NEXT SEED HIT IS AT T+BEATS AT THE EARLIEST. The unload path is busy
//   through T (the closing slot is still in SL_UNLOAD on that cycle, which is
//   what `unload_idle` reads), so the next unload starts at T+1 at the earliest
//   and its last beat is at T+BEATS. Four, at the shipped beat count.
//   THE NEXT FINAL RETIRE IS AT T+5 AT THE EARLIEST, and that bound holds even
//   ignoring that both slots are empty: the seat handed over at T, its successor
//   can present no earlier than T+1, and `lsu_l1` publishes an outcome four or
//   five cycles past acceptance.
//
// So T+1 carries no new event of either kind and the pending slot always drains
// into it. The bound is BEATS >= 2 for the seed arm, which the elaboration guard
// already requires.
//
// ---------------------------------------------------------------------
// TIMING POSTURE OF THE ELECTION CONE
//
// The election is cut into three cones, at two places, and each cut was made
// against a measurement rather than an estimate (probe P25; the round-by-round
// record lives in `rtl/synth/probes/README.md` and its `expected.json`).
//
// The ONE-CYCLE form — retire fold -> priority encode -> AND-OR line select ->
// 32 equality compares -> the presentation registers — is 10.64 ns of data
// delay against a 6.667 ns period, with its worst launch on the OUTCOME pin
// itself. Cutting it once, at the leader's line address, leaves 6.62 ns in the
// half that runs encode -> select. Cutting it a second time, at the leader
// ONE-HOT, is what the shipped shape does, and the three cones — per slot, and
// identical between them — are:
//
//   SEED   three parallel arms, each `<its own fold of flops> -> priority
//          encode`, and one 2:1 rank selecting between the ENCODED one-hots
//          into `leader_oh_q`. Each fold is one LUT rank of registered terms
//          (none for the unload arm, one AND-NOT for the shadow-seed/fallback
//          arm, one more for the promote arm), absorbed into its own encode's
//          first rank. No outcome pin launches into the encodes — `cmd_done_q`
//          reaches only the select rank and the register's enable.
//   ELECT  `leader_oh_q` + `lane_addr_q` -> 25 one-bit AND-OR column
//          reductions -> `line_addr_q`. Four levels, and the widest of the
//          three: measured at 4.54 ns of the one-cut form's 6.62.
//   MATCH  `line_addr_q` + `lane_addr_q` -> 32 x LINE_ADDR_W compares -> mask
//          AND -> `mask_q`. Three levels off a 25-bit broadcast, measured at
//          5.55 ns — the binding cone of the shipped shape.
//
// WHY THE COLUMN SELECT STAYED IN ELECT. The other way to shorten the one-cut
// ELECT half is to register `leader_oh` at the ELECT edge and run the AND-OR
// in the MATCH cycle instead. That is refused by the MATCH measurement above:
// the compares would have to source the leader line COMBINATIONALLY from the
// same AND-OR, putting 4.5 ns of column reduction in series with 5.5 ns of
// compare — ~10 ns, back where the one-cycle form started. The only form that
// keeps select and compare genuinely parallel is a per-lane compare of every
// lane's line against every other lane's, picked by `leader_oh` — a 32 x 32
// pairwise comparator matrix, which is both a thousand 25-bit comparators and
// exactly the associative matching §5.2 forbids. Registering the one-hot one
// edge EARLIER instead leaves the select and the compare in the separate
// cycles they were already in, for the same 32 flops and no cycle at all.
//
// The first cut cost one cycle before the first line request, and would cost two
// between consecutive ones were the pair run off the outcome. The second cut is
// SCHEDULE-FREE: it moves an encode onto an edge the residual was already
// taking, so ELECT and MATCH stay one cycle each.
//
// WHAT THE SHADOW ELECTION ADDS TO THIS PICTURE — AND WHAT IT DELIBERATELY DOES
// NOT. The 4.54 and 5.55 ns above describe the COMMITTED cones and remain the
// contract; the shadow is built so that neither number can move:
//
//   - THE SEED CONE IS THE SAME CONE, AND THE SELECT IS BEHIND IT. The shadow's
//     seed is the priority encode of `residual_q & ~mask_q` — two flops, one
//     AND-NOT, the identical expression the fallback retire elects from, and
//     the SAME encode instance. The promote's deeper fold is a third arm beside
//     it, not a mask muxed into it: a select at the encode's HEAD is what P25's
//     snipe round measured and refuted (below). Running the seed a cycle
//     after the MATCH edge rather than ON it is what keeps the arm there:
//     the on-the-edge form would encode the compare bank's COMBINATIONAL output,
//     i.e. the 5.55 ns MATCH cone in series with the ~2.1 ns encode (the one-cut
//     ELECT half's 6.62 less the 4.54 the column select owns) — ~7.6 ns against
//     a 6.667 ns period, a new binding path worse than the one it must not
//     lengthen.
//   - THE ELECT CONE GAINS A DESTINATION, NOT A LEVEL. `leader_line` is
//     unchanged from its `leader_oh_q` launch to its output; `shadow_line_q` is
//     a second register on that output, enabled on cycles `line_addr_q` is not.
//     Fanout, not depth, and the cone's head sees no mux.
//   - THE MATCH CONE IS DUPLICATED, NOT SHARED. The shadow bank is its own 32 x
//     LINE_ADDR_W compares off `shadow_line_q`. A 2:1 selecting which line the
//     committed bank broadcasts would have put a level on the binding cone; a
//     second bank puts none on anything, and its own depth is the same three
//     levels off its own registered 25-bit broadcast.
//   - THE PROMOTE IS OFF BOTH. `line_addr_q` and `mask_q` take a 2:1 on their D
//     inputs (elected value or shadow register), which lands on a flop-to-flop
//     leg, and the re-seed is its own arm's encode.
//
// WHAT THE P25 SNIPE ROUND MEASURED, AND WHAT IT COST. The first shipped shape
// of the shadow election put all three seed masks behind ONE encode, selecting
// the MASK. That select rank — and, through `promote`, the retire's 32-input
// residual reduction feeding it — sat IN SERIES ahead of the prefix-zero
// network: 8 levels and 6.957 ns from `mask_q` to `leader_oh_q`, against
// nothing else in the unit worse than 5.55. 726 of 844 violating pairs captured
// at `leader_oh_q`; every shadow structure of its own (`shadow_line_q` +0.476,
// `sh_state_q` +0.344) was comfortably positive, so the regression was the seed
// cone alone. The shipped answer is the two above — one encode PER ARM with the
// select at the tail, and the residual reduction registered as the last-group
// bit — which between them leave the cone at fold -> encode -> one mux rank ->
// register and take the retire's reduction off the promote's control path as
// well. Duplicating the encode is the same area-for-depth trade the ELECT and
// MATCH banks already make, at a third of their width.
//
// THE SEAT SELECT IS THE ONE MUX THE SLOTS ADD. Every cache-face pin is a 2:1
// selection between two registers, steered by `senior_sel_q` — itself a flop,
// stable for the whole cycle. It lands on the flop -> cache-rank-load path,
// which is where the slack is: the election cones above launch from and land in
// the slots' OWN registers and never cross the select. `cmd_off_q`, the one wide
// pin left, pays the same one level over what were plain flop bit-slices. The
// payload pin does not cross the select at all: its slot bit is the low bit of a
// LUTRAM address, so the selection happens inside the bank's own decode and the
// leg is a lookup rather than a 1,024-bit mux.
//
// ---------------------------------------------------------------------
// SCHEDULE, SHARED WITH THE TIMING MODEL
//
// The timing model implements this same schedule (its coalescer carries the
// two-slot structure and reads the cache's registered outcome channel), so
// the facts below are the unit's contract on both sides of the cosim:
//
//   - WARP PULL -> FIRST LINE REQUEST. The pull spans the unload — BEATS
//     cycles, the meta pop riding the last — and the first command stands
//     THREE cycles after the meta pop (ELECT, MATCH, the registered rise):
//     BEATS+2 cycles measured from the unload's first cycle, which is the
//     form the composed pins use. The gather-busy wait is not part of this
//     number: the entry is held in the FIFO until the buffer frees and only
//     then pulled, so the count is fixed, not hazard-dependent. Hidden under
//     the cache's acceptance cadence for every warp after the first.
//   - LINE-REQUEST CADENCE. The cache's own client cadence of six, which the
//     two slots reach in steady state for successive single-group entries
//     from distinct warps — the successor's unload and first election run
//     underneath the incumbent's attempt, so the seat is the only
//     serialization left.
//   - ELECTION PIPELINING, WITHIN ONE ENTRY. A RETIRED line request's
//     successor stands at OUTCOME+1, because its ELECT/MATCH pair already ran
//     in the shadow of the predecessor's attempt (THE SHADOW ELECTION above)
//     and the outcome edge only PROMOTES it. The intra-entry group cadence is
//     therefore the cache's own client recurrence — six for granted attempts,
//     five for alloc-only ones (whose outcome lands a cycle earlier) — the
//     same number the cross-entry cadence reaches, so a multi-group entry is
//     face-paced rather than election-paced. The exception is an outcome that
//     beats its own shadow pair: the retire then walks the committed pair and
//     the successor stands at OUTCOME+3, for a group cadence of eight/seven.
//     A RETRIED request is unaffected at OUTCOME+1 — it re-presents registers
//     that were never disturbed, and leaves the shadow chain standing.
//   - CROSS-WARP ENTRY OVERLAP. A DIFFERENT warp's entry is unloaded — meta
//     pop and all BEATS beat pops — while the incumbent's line requests are
//     still in flight, so addr-FIFO occupancy drains up to one whole entry
//     ahead of the incumbent's outcome. That occupancy is what §4.3's issue
//     gate reads, so the effect is visible upstream rather than local to
//     this unit. §5.2's per-warp blocking is preserved exactly: it is the
//     start gate's same-warp term, and the overlap only ever admits a
//     different warp.
//
// FIFO OCCUPANCY UNDER THE CLAIM HAZARD: the gather-buffer gate sits before
// the entry is touched, so a load blocked on a busy gather buffer leaves its
// entry queued — the hazard adds nothing to the overlap rule above.
//
// ---------------------------------------------------------------------
// CHANNEL CONTRACTS (timing_discipline.md classification, per port group)
//
//   - mh_*_q / bh_*_q: REGISTERED forward, show-ahead FIFO heads.
//   - bh_pop / mh_pop: COMBINATIONAL backward (producer = this unit, consumer =
//     the addr FIFO). Each is illegal while its head is invalid.
//   - gcl_*_q: REGISTERED forward, a one-cycle valid pulse carrying the warp,
//     the chosen ENTRY, the destination and the expected mask. The field pins
//     are a 2:1 selection of the two slots' registers steered by the registered
//     `claim_sel_q` — stable for the whole cycle, so REGISTERED forward stands.
//   - gb_busy_q: REGISTERED forward from the gather file (asserted = blocking),
//     one bit per (warp, entry) packed `{warp, entry}` — bit `w*ENTRIES + e`.
//     This unit reads one warp's contiguous ENTRIES-bit slice at a time.
//   - cmd_*_q: REGISTERED forward — the two slots' flops ARE §5.3.3's command
//     slot, and the pins are a 2:1 selection between them steered by the
//     registered `senior_sel_q`. The pins carry a 2:1 selection rather than a
//     bare flop output, but no logic that is unstable within a cycle, which is
//     what the classification asks. cmd_stall: COMBINATIONAL backward from the
//     cache.
//   - cmd_wbeat_q: REGISTERED forward of the same class, one step further out —
//     an ASYNCHRONOUS LUTRAM read of a registered address, which is settled for
//     the whole cycle and captured in the consumer's flops. It is not a pipeline
//     stage and costs no cycle (prim_ram_mlab artifact 4).
//   - cmd_dtake: COMBINATIONAL backward (producer = the cache, consumer = this
//     unit). One cycle per store attempt that consumes its payload; it advances
//     the payload pointer and nothing else.
//   - cmd_done_q / cmd_retry_q / cmd_reason_q: REGISTERED forward, the outcome.
//     They are routed to the one slot in WAIT, which is always the senior.
//   - eret_valid_q / eret_warp_q: REGISTERED forward, a one-cycle pulse per
//     completed entry THAT HAS NO GATHER-FILE OBSERVABLE — every store, and a
//     seed-empty load (producer = this unit, consumer = §4.3's warp scheduler
//     and its per-warp LSU-outstanding counters, which do not exist yet). It is
//     an EVENT, not a level: the consumer counts pulses against its own issues,
//     and no pulse is ever dropped or repeated.
//
// INPUT CONTRACTS (the producer owns them)
//
//   - A VISIBLE META HEAD IMPLIES ITS BEATS ARE QUEUED. `lsu_agen` pushes an
//     entry's meta record on the same cycle as its LAST beat, so `mh_valid_q`
//     cannot rise before all BEATS beats are in the FIFO ahead of any later
//     entry's. The unload's BEATS-cycle occupancy — and therefore the
//     pull-to-first-request count above — rests on that. The beat advance is still qualified by `bh_valid_q`, so a violation
//     stalls the unload instead of latching a phantom beat into the working
//     register; that qualification cannot change behavior under a conforming
//     producer, and silent operand corruption is the one failure mode worth
//     spending a gate to exclude.
//   - The meta head does not retract: `mh_valid_q` stays asserted from the
//     cycle this unit observes it until its `mh_pop`.
//   - Every active lane's address is naturally aligned for `mh_size_q` and
//     therefore lies wholly inside one line (§5.1); inactive lanes are
//     don't-care and are excluded by the residual seed before they can be read.
//   - `gb_busy_q` reflects a claim by the cycle after `gcl_valid_q`. The start
//     gate and the free-entry choice may both be evaluated inside that
//     one-cycle lag; the same-warp term is what closes the race for both, as
//     THE START GATE above sets out.
//   - `cmd_dtake` pulses AT MOST ONCE PER ATTEMPT, only for a STORE, and never
//     while a burst is already walking. Every dtake rides an ARRAY GRANT (or
//     the chained-miss allocate that stands in for one), and the array's regrant
//     period is the phased walk's own N >= BEATS cycles, so two dtakes are
//     always at least a full BEATS-cycle walk apart whatever the write-through
//     record path is doing behind them. This unit states the spacing rather
//     than re-deriving it, and re-arming the pointer mid-walk is the failure it
//     excludes.
//
// Package references are fully qualified in the port list and aliased via
// localparam in the body — no import statement survives the yosys default
// frontend (rtl_coding_standard.md § Imports).
module lsu_coalescer #(
    // Lanes per warp (spec WARP_SIZE).
    parameter int unsigned LANES        = 32,
    // Lanes carried per addr-FIFO beat record — the standing AGEN cadence.
    // BEATS = LANES / BEAT_LANES.
    parameter int unsigned BEAT_LANES   = 8,
    // Per-lane address and store-word width.
    parameter int unsigned WORD_W       = 32,
    parameter int unsigned ADDR_W       = lsu_pkg::ADDR_W,
    parameter int unsigned LINE_BYTES   = lsu_pkg::LINE_BYTES,
    // Resident warps (§5.2.1).
    parameter int unsigned NUM_WARPS    = lsu_pkg::NUM_WARPS,
    parameter int unsigned WARP_W       = lsu_pkg::WARP_W,
    // Gather buffers PER RESIDENT WARP (§5.2.1) — the entry set this unit
    // claims out of. Power of two, at least two, matching the gather file's.
    parameter int unsigned ENTRIES      = 4,
    // Opaque per-command tag on the cache's client face; its low
    // WARP_W + ENTRY_W bits are THE TAG CONVENTION above.
    parameter int unsigned CLIENT_TAG_W = 16
) (
    input  logic                                 clk,
    input  logic                                 rst_n,

    // -----------------------------------------------------------------
    // Address-FIFO face — the two heads in (REGISTERED forward, show-ahead)
    // -----------------------------------------------------------------
    // The meta head describes the entry; the beat head carries its operand
    // vectors, BEAT_LANES lanes at a time: addresses in the low half (lane j of
    // the beat at [j*ADDR_W +: ADDR_W]), store words in the high half.
    input  logic                                 mh_valid_q,
    input  logic [WARP_W-1:0]                    mh_warp_q,
    input  logic [4:0]                           mh_dest_q,
    input  logic                                 mh_is_store_q,
    input  logic [1:0]                           mh_size_q,
    input  logic                                 mh_signed_q,
    input  logic [LANES-1:0]                     mh_mask_q,
    input  logic                                 bh_valid_q,
    input  logic [BEAT_LANES*(ADDR_W+WORD_W)-1:0] bh_data_q,

    // Address-FIFO face — the pops (COMBINATIONAL backward: producer = this
    // unit, consumer = the FIFO). Each is illegal while its head is invalid.
    output logic                                 bh_pop,
    output logic                                 mh_pop,

    // -----------------------------------------------------------------
    // Gather-file face — the claim (§5.2.1)
    // -----------------------------------------------------------------
    // REGISTERED forward, one cycle per load entry. The expected mask IS the
    // residual seed: the load completes when exactly these lanes have landed.
    // `gcl_entry_q` names the buffer within the warp's set — the lowest free
    // entry at the unload's last beat, latched with the rest of the meta.
    output logic                                 gcl_valid_q,
    output logic [WARP_W-1:0]                    gcl_warp_q,
    output logic [$clog2(ENTRIES)-1:0]           gcl_entry_q,
    output logic [4:0]                           gcl_dest_q,
    output logic [LANES-1:0]                     gcl_mask_q,

    // REGISTERED forward from the gather file (asserted = blocking): the
    // (warp, entry) buffer is claimed by an in-flight load. Packed
    // {warp, entry} — bit `w*ENTRIES + e`.
    input  logic [NUM_WARPS*ENTRIES-1:0]         gb_busy_q,

    // -----------------------------------------------------------------
    // L1 client face — the command slot out (§5.3.3's registered forward edge)
    // -----------------------------------------------------------------
    // The presenting slot's flops ARE the slot; these pins select between the
    // two slots' halves. `cmd_off_q` is a warp-constant slice of the presenting
    // slot's working register and does not change between one warp's line
    // requests.
    output logic                                 cmd_valid_q,
    output logic                                 cmd_is_store_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_q,
    // The two slots' lines and the seat that selects between them, exported
    // UNMUXED beside cmd_line_addr_q (`cmd_line_addr_q == cmd_line_sel_q ?
    // cmd_line_addr_hi_q : cmd_line_addr_lo_q` on every cycle). A consumer
    // whose live cone opens with a compare against the line — the cache's
    // write-record aliases, the MSHR's merge scan — runs the compare on both
    // slots and selects the VERDICT, so the seat's 2:1 stands behind the
    // compare instead of ahead of it.
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_lo_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0] cmd_line_addr_hi_q,
    output logic                                 cmd_line_sel_q,
    output logic [1:0]                           cmd_size_q,
    output logic                                 cmd_signed_q,
    output logic [LANES-1:0]                     cmd_mask_q,
    output logic [LANES*$clog2(LINE_BYTES)-1:0]  cmd_off_q,
    output logic [CLIENT_TAG_W-1:0]              cmd_tag_q,

    // The store payload, ONE eight-lane beat per cycle (THE STORE WORDS ARE A
    // BEAT BUS). Beat 0 stands while the command is presented; `cmd_dtake`
    // starts the walk that puts beat p on the pin during dtake+p.
    output logic [BEAT_LANES*WORD_W-1:0]         cmd_wbeat_q,

    // COMBINATIONAL backward from the cache (asserted = blocking). Acceptance
    // is `cmd_valid_q && !cmd_stall`.
    input  logic                                 cmd_stall,

    // COMBINATIONAL backward from the cache: the presented STORE's payload is
    // being consumed from this cycle on. One pulse per attempt, stores only,
    // never inside an active walk (see INPUT CONTRACTS).
    input  logic                                 cmd_dtake,

    // -----------------------------------------------------------------
    // L1 client face — the attempt outcome in (REGISTERED forward)
    // -----------------------------------------------------------------
    input  logic                                 cmd_done_q,
    input  logic                                 cmd_retry_q,
    input  logic [1:0]                           cmd_reason_q,

    // -----------------------------------------------------------------
    // Entry-retire event out (REGISTERED forward)
    // -----------------------------------------------------------------
    // One cycle per completed entry that has NO GATHER-FILE OBSERVABLE — every
    // store, and a seed-empty load — naming its warp. Producer = this unit;
    // consumer = §4.3's warp scheduler, whose per-warp LSU-outstanding counters
    // release a warp's next global-memory issue on it (that consumer is not
    // built yet). A load with live lanes reaches the scheduler through the
    // gather file's writeback instead and pulses nothing here, so the two
    // observables partition the entries exactly once each. It is an EVENT —
    // every such entry pulses exactly once, and a pulse is never dropped.
    output logic                                 eret_valid_q,
    output logic [WARP_W-1:0]                    eret_warp_q,

    // -----------------------------------------------------------------
    // Status out (REGISTERED forward, observability)
    // -----------------------------------------------------------------
    // No entry held in either slot, nothing presented, no attempt outstanding —
    // the coalescer's half of a quiescence check.
    output logic                                 idle_q
);

    localparam int unsigned OFF_W       = $clog2(LINE_BYTES);
    localparam int unsigned LINE_ADDR_W = ADDR_W - OFF_W;
    localparam int unsigned BEATS       = LANES / BEAT_LANES;
    localparam int unsigned BCNT_W      = (BEATS > 1) ? $clog2(BEATS) : 1;
    // The gather file's entry index, and the tag field that carries it.
    localparam int unsigned ENTRY_W     = $clog2(ENTRIES);

    // Two entry slots, A (index 0) and B (index 1). The count is structural
    // rather than a knob: the roles are SENIOR and JUNIOR, one of each, and
    // every slot pointer below is the single bit that names one of two.
    localparam int unsigned SLOTS = 2;

    // The store-word bank: one row per {slot, beat}, one eight-lane group wide.
    localparam int unsigned WBEAT_W   = BEAT_LANES * WORD_W;
    localparam int unsigned SW_DEPTH  = SLOTS * BEATS;
    localparam int unsigned SW_ADDR_W = 1 + BCNT_W;

    // The beat counter's increment, part-selected rather than cast (apostrophe
    // casts are outside the frontend-intersection subset).
    localparam logic [BCNT_W-1:0] BCNT_ONE = {{(BCNT_W-1){1'b0}}, 1'b1};

    // Elaboration guards, in the house static-assert idiom (an instance of a
    // module that does not exist, so a violation fails elaboration under the
    // assertion's NAME and costs nothing when it holds).
    localparam int BAD_BEATS     = ((BEATS * BEAT_LANES != LANES)
                                    || ((1 << BCNT_W) != BEATS)
                                    || (BEATS < 2)) ? 1 : 0;
    localparam int BAD_LINE      = (((1 << OFF_W) != LINE_BYTES)
                                    || (ADDR_W <= OFF_W)) ? 1 : 0;
    localparam int BAD_WARPS     = ((1 << WARP_W) != NUM_WARPS) ? 1 : 0;
    localparam int BAD_ENTRIES   = (((1 << ENTRY_W) != ENTRIES)
                                    || (ENTRIES < 2)) ? 1 : 0;
    localparam int BAD_TAG_WIDTH = (CLIENT_TAG_W < (WARP_W + ENTRY_W)) ? 1 : 0;
    // The beat record packs addresses and store words symmetrically, so the
    // unpack (and the offset slices behind the wide pins) only line up when
    // the two widths agree — the same clause `lsu_agen` and `lsu_addr_fifo`
    // guard on their side of the record.
    localparam int BAD_WORD_W    = (WORD_W != ADDR_W) ? 1 : 0;
    generate
    if (BAD_BEATS != 0) begin : g_beats_guard
        lsu_coalescer_lanes_must_split_into_a_power_of_two_beats u_static_assert ();
    end
    if (BAD_LINE != 0) begin : g_line_guard
        lsu_coalescer_line_bytes_must_be_a_power_of_two_inside_the_address u_static_assert ();
    end
    if (BAD_WARPS != 0) begin : g_warps_guard
        lsu_coalescer_num_warps_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_ENTRIES != 0) begin : g_entries_guard
        lsu_coalescer_entries_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_TAG_WIDTH != 0) begin : g_tag_guard
        lsu_coalescer_client_tag_must_hold_a_warp_and_entry_id u_static_assert ();
    end
    if (BAD_WORD_W != 0) begin : g_word_w_guard
        lsu_coalescer_word_width_must_be_the_address_width u_static_assert ();
    end
    endgenerate

    // ---- per-slot state -------------------------------------------------------
    typedef enum logic [2:0] {
        SL_EMPTY   = 3'd0,
        SL_UNLOAD  = 3'd1,
        SL_ELECT   = 3'd2,
        SL_MATCH   = 3'd3,
        SL_READY   = 3'd4,
        SL_PRESENT = 3'd5,
        SL_WAIT    = 3'd6
    } slot_state_e;

    slot_state_e            slot_state_q [SLOTS];
    slot_state_e            slot_state_d [SLOTS];
    logic [LANES-1:0]       residual_q   [SLOTS];

    // The elected leader, one-hot over the residual the ELECT cycle that reads
    // it belongs to — the slot's own on a committed election, the residual minus
    // the standing group on a shadow one. Settled for the whole of that cycle by
    // construction; see THE ELECTION and THE SHADOW ELECTION in the header.
    logic [LANES-1:0]       leader_oh_q  [SLOTS];

    // The shadow election's four-state walk and its pair of result registers.
    // The walk runs under the slot's own attempt on the cones the committed
    // election is not using, so the next group stands elected when the outcome
    // lands and the retire only has to promote it.
    typedef enum logic [2:0] {
        SH_IDLE  = 3'd0,
        SH_SEED  = 3'd1,
        SH_ELECT = 3'd2,
        SH_MATCH = 3'd3,
        SH_VALID = 3'd4
    } shadow_state_e;

    shadow_state_e          sh_state_q   [SLOTS];
    shadow_state_e          sh_state_d   [SLOTS];
    logic [LINE_ADDR_W-1:0] shadow_line_q [SLOTS];
    logic [LANES-1:0]       shadow_mask_q [SLOTS];

    // THE LAST-GROUP BIT: "the residual this slot is presenting from empties
    // with the group standing in `mask_q`", registered rather than reduced on
    // the retire. See THE LAST-GROUP BIT in the header for the two writing
    // edges and why the bit is settled before every outcome that reads it.
    logic [SLOTS-1:0]       last_group_q;

    // THE WORKING REGISTERS — one per slot, the sim's `current_entry_`, and the
    // only copy of each warp's address vector anywhere in the unit. The store
    // words are the LUTRAM bank below, not flops.
    logic [ADDR_W-1:0]      lane_addr_q  [SLOTS][LANES];

    // The per-slot presentation halves the cache face selects between.
    logic [LINE_ADDR_W-1:0] line_addr_q  [SLOTS];
    logic [LANES-1:0]       mask_q       [SLOTS];

    // The per-slot latched meta. The warp, ENTRY and destination fields serve
    // two faces that select from them independently — see THE CLAIM AND THE
    // TAG. `meta_entry_q` is the gather entry this slot's load claimed, chosen
    // at the unload's last beat and carried on both the claim and every one of
    // this entry's command tags.
    logic [SLOTS-1:0]       meta_is_store_q;
    logic [SLOTS-1:0]       meta_signed_q;
    logic [1:0]             meta_size_q  [SLOTS];
    logic [WARP_W-1:0]      meta_warp_q  [SLOTS];
    logic [ENTRY_W-1:0]     meta_entry_q [SLOTS];
    logic [4:0]             meta_dest_q  [SLOTS];

    // The beat counter is SHARED: only one slot unloads at a time, and each
    // unload runs exactly BEATS beats, so the counter is always aligned with
    // whichever slot is filling.
    logic [BCNT_W-1:0]      beat_cnt_q;

    // The three one-bit pointers, each naming one of two slots.
    //   fill_sel_q   the slot the next admitted entry goes to; toggles on every
    //                admission, which is what keeps admissions in FIFO order.
    //   senior_sel_q the seat: the slot that owns the cache face.
    //   claim_sel_q  the slot whose fields the gather claim face shows.
    logic                   fill_sel_q;
    logic                   senior_sel_q;
    logic                   claim_sel_q;

    // The payload walk (THE STORE WORDS ARE A BEAT BUS). `dptr_q` names the row
    // on the pin, `dburst_q` says a walk is in progress, and `dsel_q` is the
    // seat captured at the dtake edge — the slot the walk belongs to, held
    // across the handover the ending entry's retire performs mid-walk.
    logic                   dsel_q;
    logic [BCNT_W-1:0]      dptr_q;
    logic                   dburst_q;

    // ---- per-slot combinational -----------------------------------------------
    logic [SLOTS-1:0]       unload_beat_s;
    logic [SLOTS-1:0]       unload_last_s;
    logic [SLOTS-1:0]       retire_now_s;
    logic [SLOTS-1:0]       retry_now_s;
    logic [SLOTS-1:0]       retire_free;     // final retire: the residual emptied
    logic [SLOTS-1:0]       seed_free;       // a fully inactive entry, at unload
    logic [SLOTS-1:0]       slot_frees;      // goes EMPTY at this edge
    logic [SLOTS-1:0]       slot_vacant;     // EMPTY now, or freeing at this edge
    logic [SLOTS-1:0]       slot_open;       // the START GATE's vacancy (below)
    logic [SLOTS-1:0]       admit_oh;        // takes the meta head at this edge
    logic [SLOTS-1:0]       raise_oh;        // raises cmd_valid_q at this edge
    logic [SLOTS-1:0]       promote;         // retire takes the shadow pair
    logic [SLOTS-1:0]       sh_seed_now;     // the shadow's leader encode edge
    logic [SLOTS-1:0]       senior_oh_q;
    logic [SLOTS-1:0]       senior_hand_oh;
    logic [LANES-1:0]       next_residual   [SLOTS];
    logic [LANES-1:0]       shadow_residual [SLOTS];
    logic [LANES-1:0]       residual_d      [SLOTS];
    logic [LANES-1:0]       leader_oh_d     [SLOTS];
    logic [LANES-1:0]       head_oh;                    // encode(mh_mask_q)
    logic [LANES-1:0]       next_oh         [SLOTS];    // encode(next_residual)
    logic [LANES-1:0]       shadow_oh       [SLOTS];    // encode(shadow_residual)
    logic [LINE_ADDR_W-1:0] leader_line     [SLOTS];
    logic [LANES-1:0]       match           [SLOTS];
    logic [LANES-1:0]       shadow_match    [SLOTS];

    // ---- the unload -----------------------------------------------------------
    // The FIFO heads are one resource, so the start gate stays closed for the
    // whole of a slot's UNLOAD — including its last beat, where the meta head
    // still belongs to the entry being filled and would be misread by a gate.
    logic unload_idle;
    logic seed_empty;

    assign unload_idle = (slot_state_q[0] != SL_UNLOAD) && (slot_state_q[1] != SL_UNLOAD);
    // A divergent op with no live lane: nothing to request, nothing to claim.
    assign seed_empty  = (mh_mask_q == '0);

    assign bh_pop = |unload_beat_s;
    assign mh_pop = |unload_last_s;

    // ---- the client-face handshake -------------------------------------------
    // Acceptance is the cache's own `lu_accept` seen from this side; see the
    // header's protocol section for why valid falls one cycle later and the
    // data fields do not.
    logic cmd_accept;

    assign cmd_accept = cmd_valid_q && !cmd_stall;

    // ---- the seat -------------------------------------------------------------
    // `senior_hand_oh` is the seat AFTER this cycle's handover and is what the
    // presentation protocol keys on. `senior_sel_d` additionally re-points the
    // seat at an admitted sole occupant; that correction can only ever elect a
    // slot entering UNLOAD, so it never changes who may raise valid.
    logic senior_frees;
    logic senior_hand_sel;
    logic senior_sel_d;
    logic fill_slot_open;
    logic other_slot_open;
    logic start_fire;

    assign senior_oh_q     = {senior_sel_q, ~senior_sel_q};
    assign senior_frees    = |(senior_oh_q & slot_frees);
    assign senior_hand_sel = senior_frees ? ~senior_sel_q : senior_sel_q;
    assign senior_hand_oh  = {senior_hand_sel, ~senior_hand_sel};

    assign fill_slot_open  = fill_sel_q ? slot_open[1] : slot_open[0];
    assign other_slot_open = fill_sel_q ? slot_open[0] : slot_open[1];

    assign senior_sel_d = (start_fire && other_slot_open) ? fill_sel_q : senior_hand_sel;

    // ---- the start gate -------------------------------------------------------
    // Tested on the meta head BEFORE the entry is pulled, which is what holds a
    // blocked load in the FIFO the way the sim's claim-before-pop does. The
    // qualification by `mh_valid_q` also keeps an invalid head's warp field out
    // of the busy-vector index. See THE START GATE in the header for why the
    // same-warp term carries both §5.2's per-warp blocking and the `gb_busy_q`
    // lag race, and why a FREEING slot is not an occupied one.
    logic gather_block;
    logic warp_conflict;

    // The meta head's warp's ENTRIES-bit busy slice, and the entry a claim
    // would take out of it. The slice base is a concatenation rather than a
    // multiply — `{warp, 0}` IS `warp * ENTRIES` when ENTRIES is a power of two
    // (guarded) — so no width-mixed arithmetic appears in an index.
    logic [ENTRIES-1:0] mh_entry_busy;
    logic [ENTRIES-1:0] mh_entry_free;
    logic [ENTRIES-1:0] free_oh;
    logic [ENTRY_W-1:0] free_entry;

    assign mh_entry_busy = gb_busy_q[{mh_warp_q, {ENTRY_W{1'b0}}} +: ENTRIES];
    assign mh_entry_free = ~mh_entry_busy;

    // §5.2.1's structural hazard at ENTRIES buffers per warp: a load waits only
    // when the warp's WHOLE SET is claimed. See THE GATHER TERM in the header
    // for why this is exact rather than belt-and-braces today.
    assign gather_block  = mh_valid_q && !mh_is_store_q && (&mh_entry_busy);
    assign warp_conflict = (!slot_open[0] && (meta_warp_q[0] == mh_warp_q))
                        || (!slot_open[1] && (meta_warp_q[1] == mh_warp_q));
    assign start_fire    = mh_valid_q && !gather_block && !warp_conflict
                        && unload_idle && fill_slot_open;

    assign admit_oh = start_fire ? {fill_sel_q, ~fill_sel_q} : {SLOTS{1'b0}};

    // ---- the free-entry choice (§5.2.1's allocation) --------------------------
    // The LOWEST FREE entry of the claiming warp's set, through the same
    // `prio_lowest_oh` encoder the leader election uses — ENTRIES bits instead
    // of LANES, off registered state (`gb_busy_q`, `mh_warp_q`), landing in a
    // flop at the unload's last beat. An all-busy slice encodes to ALL ZERO
    // (the module's zero-in/zero-out clause) and the binary fold below then
    // reads entry 0, which no load can reach (the start gate refused it) and no
    // store reads.
    prio_lowest_oh #(
        .WIDTH  (ENTRIES)
    ) u_free_entry_oh (
        .in_vec (mh_entry_free),
        .out_oh (free_oh)
    );

    always_comb begin
        free_entry = '0;
        for (int unsigned b = 0; b < ENTRY_W; b++) begin
            for (int unsigned k = 0; k < ENTRIES; k++) begin
                if (((k >> b) & 32'd1) != 32'd0) begin
                    free_entry[b] = free_entry[b] | free_oh[k];
                end
            end
        end
    end

    // ---- the election (§5.2), cut into three cones, one copy per slot ---------
    // §5.2's rule is cut twice — at the leader's ONE-HOT and at the leader's
    // LINE ADDRESS — into two cycles and one register load:
    //
    //   SEED   priority-encodes this slot's residual NEXT value into its
    //          `leader_oh_q`, on the edge that loads the residual. Not a cycle:
    //          the slot's last unload beat and its retire's outcome are the only
    //          edges that move its residual and are exactly the edges that enter
    //          ELECT.
    //   ELECT  selects the leader's line address by AND-OR over this slot's
    //          address columns, against its REGISTERED one-hot, and registers it
    //          in `line_addr_q`, which doubles as the registered leader LINE.
    //   MATCH  compares every lane's line address against that REGISTERED line,
    //          ANDs the residual in, and registers `mask_q`.
    //
    // The header's TIMING POSTURE section carries the measurements behind both
    // cuts, the reason the column select stayed in ELECT rather than moving
    // behind the registered one-hot into MATCH, and why the two copies are not
    // one shared bank behind a mux.

    // genvars declared outside the loop headers, and every loop inside an
    // explicit generate region: Quartus Lite rejects both inline forms
    // (rtl_coding_standard.md § The subset is pinned empirically).
    genvar gs;
    genvar gi;
    genvar gb;

    // The unload arm of the seed select, shared by both slots: the meta head is
    // one FIFO resource and only one slot unloads at a time, so one encode of
    // `mh_mask_q` serves whichever slot is filling. No fold stands in front of
    // it — an entry's seed IS the head's active mask.
    prio_lowest_oh #(
        .WIDTH  (LANES)
    ) u_head_oh (
        .in_vec (mh_mask_q),
        .out_oh (head_oh)
    );

    generate
    for (gs = 0; gs < SLOTS; gs++) begin : g_slot
        assign unload_beat_s[gs] = (slot_state_q[gs] == SL_UNLOAD) && bh_valid_q;
        // BEATS is a power of two (guarded), so "every counter bit set" IS the
        // last beat and no width-matched comparison constant is needed.
        assign unload_last_s[gs] = unload_beat_s[gs] && (&beat_cnt_q);

        // Only the senior ever holds the cache face, so only the senior can be
        // in SL_WAIT — the outcome routes to the one slot that is.
        assign retire_now_s[gs] = (slot_state_q[gs] == SL_WAIT) && cmd_done_q && !cmd_retry_q;
        assign retry_now_s[gs]  = (slot_state_q[gs] == SL_WAIT) && cmd_done_q && cmd_retry_q;

        // The lanes still owed once the STANDING group is subtracted. Two of
        // this slot's registers and one AND-NOT — and, unlike the retire it
        // gates, it is SETTLED from this slot's MATCH edge through its outcome,
        // which is what the shadow election reads it for.
        assign next_residual[gs] = residual_q[gs] & ~mask_q[gs];
        // The lanes still owed once the SHADOW group is also subtracted: the
        // mask the group AFTER the one being promoted is elected from.
        assign shadow_residual[gs] = next_residual[gs] & ~shadow_mask_q[gs];
        // The residual's next value. The two arms are mutually exclusive by
        // state (`unload_last_s` is SL_UNLOAD, `retire_now_s` is SL_WAIT), so
        // the select is a formality that keeps one expression on one wire.
        assign residual_d[gs] = unload_last_s[gs] ? mh_mask_q : next_residual[gs];

        // THE LAST-GROUP BIT IS THE RESIDUAL-EMPTY TEST, READ OFF A FLOP. The
        // retire's `next_residual == '0` is a 32-input reduction, and every
        // consumer of it — the seat handover, the start gate's vacancy, the
        // promote, the state decode — sat behind those two LUT ranks. The test
        // is instead REGISTERED one cycle after the slot's MATCH edge, off the
        // very registers the shadow seed reads on that same edge (THE LAST-GROUP
        // BIT in the header carries the settled-by-every-retire argument), so
        // the retire itself is one AND of two flops.
        assign retire_free[gs] = retire_now_s[gs] && last_group_q[gs];
        assign seed_free[gs]   = unload_last_s[gs] && seed_empty;
        assign slot_frees[gs]  = seed_free[gs] || retire_free[gs];
        assign slot_vacant[gs] = (slot_state_q[gs] == SL_EMPTY) || slot_frees[gs];
        // THE START GATE'S VACANCY OMITS THE SEED-FREE ARM, and that is exact
        // rather than an approximation: `seed_free[gs]` holds only while this
        // slot is in SL_UNLOAD, and every consumer of `slot_open` is ANDed with
        // `unload_idle`, which is false on exactly those cycles. Dropping the
        // arm therefore cannot change an admission — and it keeps the meta
        // head's 32-input `seed_empty` reduction out of the start gate's cone
        // entirely, leaving it on the one-cycle UNLOAD state decode it also
        // feeds.
        assign slot_open[gs]   = (slot_state_q[gs] == SL_EMPTY) || retire_free[gs];

        // The retire takes the shadow pair when one stands and lanes are left;
        // otherwise it walks this slot's committed ELECT/MATCH pair, which is
        // the fallback the header's schedule argument keeps reachable.
        assign promote[gs]     = retire_now_s[gs] && !retire_free[gs]
                              && (sh_state_q[gs] == SH_VALID);
        assign sh_seed_now[gs] = (sh_state_q[gs] == SH_SEED);

        // A slot raises valid when it holds the seat on the next cycle and its
        // group is already registered. SL_READY is the junior's parking state;
        // a senior in SL_MATCH holds the seat by construction and so never
        // parks.
        assign raise_oh[gs] = senior_hand_oh[gs]
                           && ((slot_state_q[gs] == SL_MATCH)
                               || (slot_state_q[gs] == SL_READY));

        // THE THREE SEED ARMS ARE ENCODED IN PARALLEL AND SELECTED AT THE TAIL.
        // One encode behind a 3:1 select put a select rank — and, through
        // `promote`, the retire's residual test — IN SERIES BEFORE a 32-lane
        // prefix-zero network. Each arm instead folds only as deep as it needs
        // and runs its own encode off flops, and the select is a single rank of
        // 2:1s on ENCODED one-hots at `leader_oh_q`'s D input. Same area
        // argument as the duplicated ELECT/MATCH banks above: area for depth.
        // The unload arm needs no fold at all and is SHARED between the slots —
        // `mh_mask_q` is one FIFO head, not per-slot state (`head_oh`, above).
        // Each arm's encode is its OWN `prio_lowest_oh` instance: folding them
        // into one behind a mask select is exactly the shape the P25 snipe
        // round measured and refuted.
        prio_lowest_oh #(
            .WIDTH  (LANES)
        ) u_next_oh (
            .in_vec (next_residual[gs]),
            .out_oh (next_oh[gs])
        );

        prio_lowest_oh #(
            .WIDTH  (LANES)
        ) u_shadow_oh (
            .in_vec (shadow_residual[gs]),
            .out_oh (shadow_oh[gs])
        );

        // The three edges are mutually exclusive by state (SL_UNLOAD, SL_WAIT
        // with a standing shadow pair, and everything else — a shadow seed or a
        // retire falling back to a committed election, both of which elect from
        // the plain residual).
        assign leader_oh_d[gs] = unload_last_s[gs] ? head_oh
                               : (promote[gs] ? shadow_oh[gs] : next_oh[gs]);

        for (gb = 0; gb < LINE_ADDR_W; gb++) begin : g_leader_line
            logic [LANES-1:0] line_col;
            for (gi = 0; gi < LANES; gi++) begin : g_col
                assign line_col[gi] = lane_addr_q[gs][gi][OFF_W + gb];
            end
            assign leader_line[gs][gb] = |(leader_oh_q[gs] & line_col);
        end

        for (gi = 0; gi < LANES; gi++) begin : g_match
            assign match[gs][gi] = residual_q[gs][gi]
                                && (lane_addr_q[gs][gi][ADDR_W-1:OFF_W] == line_addr_q[gs]);
        end

        // THE SHADOW COMPARE BANK — a second, independent 32-lane bank off this
        // slot's own `shadow_line_q`. Nothing here touches the committed bank
        // above: sharing one bank behind a 2:1 on the 25-bit line broadcast
        // would put a level on the unit's binding cone, and the whole point of
        // the shadow is that no committed cone moves.
        for (gi = 0; gi < LANES; gi++) begin : g_shadow_match
            assign shadow_match[gs][gi] = next_residual[gs][gi]
                                       && (lane_addr_q[gs][gi][ADDR_W-1:OFF_W]
                                           == shadow_line_q[gs]);
        end
    end
    endgenerate

    // ---- control --------------------------------------------------------------
    always_comb begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            slot_state_d[s] = slot_state_q[s];
            case (slot_state_q[s])
                SL_EMPTY: begin
                    slot_state_d[s] = SL_EMPTY;
                end
                SL_UNLOAD: begin
                    if (unload_last_s[s]) begin
                        slot_state_d[s] = seed_empty ? SL_EMPTY : SL_ELECT;
                    end
                end
                SL_ELECT: begin
                    slot_state_d[s] = SL_MATCH;
                end
                SL_MATCH: begin
                    slot_state_d[s] = raise_oh[s] ? SL_PRESENT : SL_READY;
                end
                SL_READY: begin
                    if (raise_oh[s]) begin
                        slot_state_d[s] = SL_PRESENT;
                    end
                end
                SL_PRESENT: begin
                    if (cmd_accept) begin
                        slot_state_d[s] = SL_WAIT;
                    end
                end
                SL_WAIT: begin
                    // A RETRY re-presents the group that is already in this
                    // slot's presentation registers: no re-election, nothing
                    // reloaded. A RETIRE with lanes left PROMOTES the pair the
                    // shadow election already stood — straight back to PRESENT,
                    // no election cycle at all — or, when that pair has not
                    // finished, walks this slot's committed election for what
                    // is left. A retire that empties the residual ends the
                    // entry, and a slot ending its entry may take the next one
                    // on the same cycle.
                    if (retry_now_s[s]) begin
                        slot_state_d[s] = SL_PRESENT;
                    end else if (retire_now_s[s]) begin
                        if (promote[s]) begin
                            slot_state_d[s] = SL_PRESENT;
                        end else if (!retire_free[s]) begin
                            slot_state_d[s] = SL_ELECT;
                        end else begin
                            slot_state_d[s] = SL_EMPTY;
                        end
                    end
                end
                default: slot_state_d[s] = SL_EMPTY;
            endcase

            // THE ADMISSION IS APPLIED LAST, not inside the two branches that
            // can take it, and that is exact rather than a restructuring: an
            // admission needs `slot_open[s]`, which holds only in SL_EMPTY or
            // on this slot's own final retire, and the case above lands
            // SL_EMPTY in both. Applying it here leaves `admit_oh` — and with
            // it the whole start-gate cone — ONE LUT rank from the state
            // register instead of behind the case's own two.
            if (admit_oh[s]) begin
                slot_state_d[s] = SL_UNLOAD;
            end
        end
    end

    // ---- the shadow election's walk -------------------------------------------
    // Armed on the slot's own MATCH edge, restarted on a promote (that outcome
    // edge IS the next pair's seed edge), and cleared by anything that makes the
    // standing pair meaningless — a fresh entry, or a retire that did not
    // promote. A RETRY is deliberately absent: it disturbs nothing, so the walk
    // keeps its place and the pair keeps standing.
    always_comb begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            case (sh_state_q[s])
                SH_SEED:  sh_state_d[s] = SH_ELECT;
                SH_ELECT: sh_state_d[s] = SH_MATCH;
                SH_MATCH: sh_state_d[s] = SH_VALID;
                default:  sh_state_d[s] = sh_state_q[s];
            endcase

            if (unload_last_s[s] || (retire_now_s[s] && !promote[s])) begin
                sh_state_d[s] = SH_IDLE;
            end else if (promote[s]) begin
                sh_state_d[s] = SH_ELECT;
            end else if (slot_state_q[s] == SL_MATCH) begin
                sh_state_d[s] = SH_SEED;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                slot_state_q[s] <= SL_EMPTY;
                sh_state_q[s]   <= SH_IDLE;
                residual_q[s]   <= '0;
                leader_oh_q[s]  <= '0;
                last_group_q[s] <= 1'b0;
            end
            beat_cnt_q   <= '0;
            fill_sel_q   <= 1'b0;
            senior_sel_q <= 1'b0;
            claim_sel_q  <= 1'b0;
            cmd_valid_q  <= 1'b0;
            gcl_valid_q  <= 1'b0;
            idle_q       <= 1'b1;
        end else begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                slot_state_q[s] <= slot_state_d[s];
                sh_state_q[s]   <= sh_state_d[s];

                // A slot's unload walks the beats and, on the last one, seeds
                // its residual from §5.2's active mask. Otherwise its residual
                // moves only on its own retire — the election reads a mask that
                // is settled for the whole ELECT/MATCH pair, and for the whole
                // attempt the shadow election runs under.
                if (unload_last_s[s] || retire_now_s[s]) begin
                    residual_q[s] <= residual_d[s];
                end

                // The leader one-hot rides those same two edges, encoded from
                // the same value, so registering the encode here rather than in
                // the ELECT cycle is free of schedule and leaves ELECT with the
                // column select alone. It rides ONE more: the shadow election's
                // seed, one cycle after this slot's MATCH edge, which is where
                // the same encode reads the same two registers for the NEXT
                // group. The three edges are mutually exclusive by state
                // (SL_UNLOAD, SL_WAIT, and the cycle after SL_MATCH).
                if (unload_last_s[s] || retire_now_s[s] || sh_seed_now[s]) begin
                    leader_oh_q[s] <= leader_oh_d[s];
                end

                // The last-group bit rides the SHADOW SEED edge — the cycle
                // after this slot's MATCH, where `residual_q` and `mask_q` are
                // both settled and the shadow's own encode already reads them —
                // and the PROMOTE edge, which installs a new pair and so must
                // restate the test for it: the promoted group leaves exactly
                // `shadow_residual` behind. The two edges are mutually
                // exclusive by shadow state (SH_SEED vs SH_VALID).
                if (sh_seed_now[s]) begin
                    last_group_q[s] <= (next_residual[s] == '0);
                end else if (promote[s]) begin
                    last_group_q[s] <= (shadow_residual[s] == '0);
                end
            end

            // Both slots are EMPTY next cycle exactly when each is vacant now
            // and takes no admission — and since an admission implies
            // `start_fire`, and `start_fire` implies the filling slot takes
            // one, that is "both vacant and no start". Written that way rather
            // than as a decode of `slot_state_d` so the status flop sits one
            // rank behind the start gate instead of behind the state decode
            // the gate itself feeds.
            idle_q <= slot_vacant[0] && slot_vacant[1] && !start_fire;

            if (|unload_beat_s) begin
                beat_cnt_q <= beat_cnt_q + BCNT_ONE;
            end
            if (start_fire) begin
                fill_sel_q <= ~fill_sel_q;
            end
            senior_sel_q <= senior_sel_d;

            // The claim (§5.2.1), armed by the unload's last beat rather than
            // by the ELECT cycle: ELECT is entered once per LINE REQUEST, and a
            // load claims once per ENTRY. The last unload beat is the one event
            // that happens exactly once per entry and already carries the whole
            // condition — the meta head's direction and its active mask — and
            // the buffer is known free from the start gate. `claim_sel_q` is
            // written on the same edge so the claim face shows the FILLING
            // slot's fields on the pulse cycle, whichever slot that is.
            gcl_valid_q <= (|unload_last_s) && !seed_empty && !mh_is_store_q;
            if (|unload_last_s) begin
                claim_sel_q <= unload_last_s[1];
            end

            // Valid rises with a group MATCH just registered by the slot taking
            // the seat, with a parked junior inheriting the seat, with a
            // re-presentation of the group already in the senior's registers,
            // or with a PROMOTE — the senior's next group arriving in its
            // presentation registers on the outcome edge itself. It falls the
            // cycle after the cache took the command.
            if ((|raise_oh) || (|retry_now_s) || (|promote)) begin
                cmd_valid_q <= 1'b1;
            end else if (cmd_accept) begin
                cmd_valid_q <= 1'b0;
            end
        end
    end

    // ---- the working registers ------------------------------------------------
    // no-reset: lane_addr_q is read only through its own slot's election (gated
    // by that slot's residual_q, reset) and through the warp-constant offset pin
    // (gated by cmd_valid_q, reset), neither of which can be set before that
    // slot has taken a full unload.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (unload_beat_s[s]) begin
                for (int unsigned j = 0; j < BEAT_LANES; j++) begin
                    lane_addr_q[s][beat_cnt_q * BEAT_LANES + j] <=
                        bh_data_q[j * ADDR_W +: ADDR_W];
                end
            end
        end
    end

    // ---- the store-word bank and its beat pin ---------------------------------
    // The unload's beat writes one row; the pin reads one row. Both addresses
    // are {slot, beat}, and the header's THE STORE WORDS ARE A BEAT BUS carries
    // the schedule, the latching rule and the same-address discharge.
    logic [SW_ADDR_W-1:0] sw_waddr;
    logic [SW_ADDR_W-1:0] sw_raddr;
    logic                 wbeat_sel;

    // THE SLOT BIT IS READ OFF THE UNLOAD VECTOR because that vector is one-hot:
    // only one slot ever unloads at a time, since the FIFO heads are one resource
    // and the start gate stays closed for the whole of a slot's unload (see the
    // unload block above). With SLOTS = 2 that makes `unload_beat_s[1]` the
    // filling slot's index outright — no priority encode, and the write enable
    // below is the same vector ORed.
    assign sw_waddr  = {unload_beat_s[1], beat_cnt_q};
    // The seat while nothing is walking — which is what stands beat 0 of the
    // PRESENTED command on the pin — and the walk's own captured slot otherwise.
    assign wbeat_sel = dburst_q ? dsel_q : senior_sel_q;
    assign sw_raddr  = {wbeat_sel, dptr_q};

    prim_ram_mlab #(
        .WIDTH (WBEAT_W),
        .DEPTH (SW_DEPTH)
    ) u_store_words (
        .clk   (clk),
        .wen   (|unload_beat_s),
        .waddr (sw_waddr),
        .wdata (bh_data_q[BEAT_LANES*ADDR_W +: WBEAT_W]),
        .raddr (sw_raddr),
        .rdata (cmd_wbeat_q)
    );

    // The walk. A dtake arms it and the pointer returns to 0 after the last row,
    // so a command with no dtake — a bounce, or any load — leaves beat 0
    // standing. BEATS is a power of two (guarded), so "every pointer bit set" IS
    // the last row.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            dsel_q   <= 1'b0;
            dptr_q   <= '0;
            dburst_q <= 1'b0;
        end else if (cmd_dtake) begin
            dsel_q   <= senior_sel_q;
            dptr_q   <= BCNT_ONE;
            dburst_q <= 1'b1;
        end else if (dburst_q) begin
            if (&dptr_q) begin
                dptr_q   <= '0;
                dburst_q <= 1'b0;
            end else begin
                dptr_q <= dptr_q + BCNT_ONE;
            end
        end
    end

    // ---- the latched meta -----------------------------------------------------
    // no-reset: read at the cache's pins under cmd_valid_q (reset); ELECT is
    // unreachable for a slot before its unload has latched them, and the claim
    // reads the meta HEAD's direction rather than this copy.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (unload_last_s[s]) begin
                meta_is_store_q[s] <= mh_is_store_q;
                meta_size_q[s]     <= mh_size_q;
                meta_signed_q[s]   <= mh_signed_q;
            end
        end
    end

    // Reset rather than qualified: these feed `gcl_warp_q` / `gcl_entry_q` and
    // the low bits of `cmd_tag_q`, pins the cache echoes onto the writeback
    // path, and a routing tag is the one place an X costs more than the flops
    // save. They are also read by the start gate's same-warp term against an
    // occupancy condition rather than a per-slot valid, so a defined power-up
    // value is what keeps that term meaningful from the first cycle.
    //
    // `meta_entry_q` rides the same edge as the warp it belongs to, which is
    // also the edge the claim is armed on — the entry the claim announces and
    // the entry every one of this entry's tags carries are one register.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                meta_warp_q[s]  <= '0;
                meta_entry_q[s] <= '0;
                meta_dest_q[s]  <= '0;
            end
        end else begin
            for (int unsigned s = 0; s < SLOTS; s++) begin
                if (unload_last_s[s]) begin
                    meta_warp_q[s]  <= mh_warp_q;
                    meta_entry_q[s] <= free_entry;
                    meta_dest_q[s]  <= mh_dest_q;
                end
            end
        end
    end

    // ---- the presentation registers -------------------------------------------
    // Loaded a half at a time, one per election cycle of the slot that owns
    // them: the line at ELECT (where it doubles as the registered leader LINE
    // the MATCH cycle compares against — `leader_oh_q` is the registered leader
    // LANE, one cut earlier), the mask at MATCH. Both are stable from the MATCH
    // edge through the outcome of every attempt the slot makes with them, which
    // is the window §5.3.3 requires — the cache reads the fields, never
    // `cmd_valid_q`, and it snapshots them into the MSHR and the array record
    // inside the attempt. A junior loads its own pair while the senior's attempt
    // is in flight; the seat select is not pointing at them.
    //
    // A PROMOTE is the third loading edge and the only one that loads both
    // halves at once: the retire takes the pair the shadow election already
    // stood, which is a 2:1 on these registers' D inputs and touches neither
    // measured cone. A RETRY loads NOTHING: re-presenting the same group is
    // exactly leaving them alone, and SL_WAIT -> SL_PRESENT touches no election
    // cycle on the way.
    //
    // no-reset: line_addr_q / mask_q are read at the cache's pins under
    // cmd_valid_q (reset), and mask_q additionally by the retire's residual
    // update under slot_state_q (reset) — both unreachable before an election
    // has loaded them.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (promote[s]) begin
                line_addr_q[s] <= shadow_line_q[s];
                mask_q[s]      <= shadow_mask_q[s];
            end else begin
                if (slot_state_q[s] == SL_ELECT) begin
                    line_addr_q[s] <= leader_line[s];
                end
                if (slot_state_q[s] == SL_MATCH) begin
                    mask_q[s] <= match[s];
                end
            end
        end
    end

    // ---- the shadow pair ------------------------------------------------------
    // The same ELECT cone, steered to a second destination on the cycles the
    // committed one is idle, and the shadow's own compare bank. Neither edge can
    // coincide with its committed twin: SL_ELECT is entered only from the two
    // events that force the walk to SH_IDLE, and SL_MATCH follows it.
    //
    // no-reset: shadow_line_q / shadow_mask_q are read only through the walk's
    // own states (shadow_line_q at SH_MATCH, which SH_ELECT always precedes) and
    // through a promote, which requires SH_VALID — reachable only once both have
    // been written. `sh_state_q` carries the reset.
    always_ff @(posedge clk) begin
        for (int unsigned s = 0; s < SLOTS; s++) begin
            if (sh_state_q[s] == SH_ELECT) begin
                shadow_line_q[s] <= leader_line[s];
            end
            if (sh_state_q[s] == SH_MATCH) begin
                shadow_mask_q[s] <= shadow_match[s];
            end
        end
    end

    // ---- the cache face, selected by the seat ---------------------------------
    // The one mux the two slots add: a 2:1 between two registers, steered by a
    // register. Stable for the whole cycle, so the REGISTERED-forward contract
    // stands unchanged (see CHANNEL CONTRACTS in the header).
    assign cmd_is_store_q  = senior_sel_q ? meta_is_store_q[1] : meta_is_store_q[0];
    assign cmd_size_q      = senior_sel_q ? meta_size_q[1]     : meta_size_q[0];
    assign cmd_signed_q    = senior_sel_q ? meta_signed_q[1]   : meta_signed_q[0];
    assign cmd_line_addr_q = senior_sel_q ? line_addr_q[1]     : line_addr_q[0];
    assign cmd_line_addr_lo_q = line_addr_q[0];
    assign cmd_line_addr_hi_q = line_addr_q[1];
    assign cmd_line_sel_q     = senior_sel_q;
    assign cmd_mask_q      = senior_sel_q ? mask_q[1]          : mask_q[0];
    // THE TAG CONVENTION: {zeros, entry, warp}, unpacked by the gather file.
    assign cmd_tag_q       = {{(CLIENT_TAG_W-WARP_W-ENTRY_W){1'b0}},
                              senior_sel_q ? meta_entry_q[1] : meta_entry_q[0],
                              senior_sel_q ? meta_warp_q[1]  : meta_warp_q[0]};

    // The warp-constant offset pin: bit-slices of the presenting slot's working
    // register behind the same seat select, holding still across every line
    // request of one warp.
    generate
    for (gi = 0; gi < LANES; gi++) begin : g_wide_pins
        assign cmd_off_q[gi*OFF_W +: OFF_W] = senior_sel_q
                                            ? lane_addr_q[1][gi][OFF_W-1:0]
                                            : lane_addr_q[0][gi][OFF_W-1:0];
    end
    endgenerate

    // ---- the gather-claim face, selected by the filling slot -------------------
    // The expected mask IS the residual seed, and the claim pulse precedes the
    // filling slot's first accepted line request, so no lane has been cleared
    // yet — one copy of the seed rather than two.
    assign gcl_warp_q  = claim_sel_q ? meta_warp_q[1]  : meta_warp_q[0];
    assign gcl_entry_q = claim_sel_q ? meta_entry_q[1] : meta_entry_q[0];
    assign gcl_dest_q  = claim_sel_q ? meta_dest_q[1]  : meta_dest_q[0];
    assign gcl_mask_q  = claim_sel_q ? residual_q[1]   : residual_q[0];

    // ---- the entry-retire event -----------------------------------------------
    // The only observable an entry has when the gather file never sees it: every
    // STORE (it claims no buffer and produces no writeback) and a SEED-EMPTY
    // LOAD (it arms no claim, so no writeback can retire it either). §4.3's
    // per-warp LSU-outstanding gate has nothing else to clear on for those, and
    // a gate waiting on a writeback that never comes would leak a budget slot
    // per entry. Every completing edge is already computed above — a final
    // retire, where the slot's own latched meta names the entry and its
    // direction, and a seed-empty unload, where no meta is latched yet so the
    // FIFO's meta HEAD (still this entry's on that cycle) names the warp and the
    // direction does not enter at all. The header's THE ENTRY-RETIRE PULSE
    // carries why the two can share an edge, why one pending register is enough
    // to hold the second, and why that register cannot be overrun.
    logic              eret_retire_hit;
    logic              eret_seed_hit;
    logic [WARP_W-1:0] eret_retire_warp;
    logic              eret_pend_q;
    logic [WARP_W-1:0] eret_pend_warp_q;

    assign eret_retire_hit  = |(retire_free & meta_is_store_q);
    assign eret_seed_hit    = |seed_free;
    assign eret_retire_warp = retire_free[1] ? meta_warp_q[1] : meta_warp_q[0];

    // Reset rather than qualified, for `meta_warp_q`'s reason: this warp id
    // routes a scheduler-side counter decrement, and an X there costs more than
    // the flops save.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            eret_valid_q     <= 1'b0;
            eret_warp_q      <= '0;
            eret_pend_q      <= 1'b0;
            eret_pend_warp_q <= '0;
        end else if (eret_retire_hit) begin
            eret_valid_q     <= 1'b1;
            eret_warp_q      <= eret_retire_warp;
            eret_pend_q      <= eret_seed_hit;
            eret_pend_warp_q <= mh_warp_q;
        end else if (eret_seed_hit) begin
            eret_valid_q     <= 1'b1;
            eret_warp_q      <= mh_warp_q;
            eret_pend_q      <= 1'b0;
        end else if (eret_pend_q) begin
            eret_valid_q     <= 1'b1;
            eret_warp_q      <= eret_pend_warp_q;
            eret_pend_q      <= 1'b0;
        end else begin
            eret_valid_q     <= 1'b0;
        end
    end

    // ---- the outcome field this unit does not steer on ------------------------
    // §5.3.3's retry causes (LINE_PINNED / TAG_STALE) call for the same action —
    // re-present the identical command — so the reason is observability for the
    // cache's own counters, not control here. Sunk rather than left dangling so
    // the lint gate keeps its teeth everywhere else (the `l1_fill_skid` idiom).
    logic unused_reason_sink;
    assign unused_reason_sink = |cmd_reason_q;

endmodule
