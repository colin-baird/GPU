// l1_mshr — the L1 data cache's miss-status holding registers (spec §5.3.1):
// the NUM_MSHRS-entry file, the same-line merge and its dependent chains, the
// per-id fill receipt, and the external-memory read-request slot the id space
// belongs to (§5.3.4 — a read id IS an MSHR index). One allocate port, one
// release port, one id-indexed entry read port, one always-published
// secondary-drain candidate.
//
// It answers exactly two questions — "which MSHR does this miss join or take?"
// and "which chain entry is drainable next?" — and owns exactly one piece of
// state, the MSHR entry. THERE IS NO DATA PLANE HERE AT ALL: a fetched line
// never passes through this unit. Everything else the §5.3 flows need lives
// above or beside it: the address split and the residency verdict
// (`l1_tag_array`), the fill beats in flight (`l1_fill_skid`), the line data
// (`l1_data_array`), the lane↔line network's arbitration, the write-through
// path, and — deliberately — THE PINS (`l1_pin_file`, see WHY THE PINS ARE NOT
// HERE below).
//
// Sim mirror: `MSHRFile` (sim/src/timing/mshr.cpp) for the file itself, plus
// the miss paths of `L1Cache::process_load` / `process_store`, the
// `complete_fill` free, and `drain_secondary_chain_head`'s candidate selection
// (sim/src/timing/cache.cpp). The sim carries no line payload, and neither does
// this unit; its `MSHREntry` has no counterpart for `meta` — spec §5.3.1's
// *Simulator note* is the record of that difference and of the fields RTL needs
// that the timing model does not.
//
// ---------------------------------------------------------------------
// THE ENTRY, AND WHAT THE METADATA COLUMNS ARE
//
// §5.3.1's entry table is `valid`, `cache_line_addr`, `is_store`, `warp_id`,
// `lane_mask`, `next_in_chain`, `is_secondary`. The first three and the last
// two are ARCHITECTURE this unit interprets: they decide allocation, merging,
// chain order and drain eligibility. Everything else is REQUEST PAYLOAD the
// unit only has to give back unchanged when the request is finally served, and
// it is stored and read and never decoded here, exactly as `l1_data_array`
// carries `cmd_tag_q`. It is also the only part of the entry that does not live
// in flops — see THE METADATA PLANE below.
//
// The payload splits into TWO KINDS, on different faces and different widths,
// because the two are produced and consumed on different schedules:
//
//   THE CONTROL COLUMN, `META_CTL_W` bits, written whole at the allocate and
//   read whole by both read ports. Its DEFAULT width is not arbitrary: it is
//   `l1_data_array`'s command record minus the two fields this unit already
//   owns (the operation, implied by `is_store`; the row, derived from the line
//   address) and minus the store words — size 2 + signed 1 + mask 32 + per-lane
//   byte offset 32x7 + tag 16 = **275 bits at the shipped L1 shape**.
//
//   THE PAYLOAD COLUMNS, `PAY_COLS` of `PAY_BEAT_W` bits — the per-lane store
//   words, one eight-lane beat group per column, 4 x 256 = 1,024 bits at the
//   shipped shape. They are written ONE COLUMN PER CYCLE on their own narrow
//   face after a STORE secondary's allocate, and read ONE COLUMN PER CYCLE by
//   the drain that replays them; nothing ever needs all four at once, so
//   nothing here is ever 1,024 bits wide. A LOAD allocation writes them not at
//   all: its drain is a GATHER and its payload is don't-care.
//
// §5.3.1's *Simulator note* names the same set (`byte_offsets[32]`,
// `store_data[32]`, `store_byte_en[32]`). The exact field layout INSIDE the
// control column is the CONTROLLER's and is deliberately not restated here — a
// second home for it would be a second thing to keep in sync.
//
// ---------------------------------------------------------------------
// THE METADATA PLANE — LUTRAM columns, and why that is free
//
// The metadata is 97% of the file's bits and the only part of it this unit
// never DECODES. In flops it was NUM_MSHRS x (control + payload) registers
// behind two wide read muxes — the worst shape fabric has (a 4-deep,
// 1,299-bit file), and the worst shape an M10K has too, since that block
// prices a word by its WIDTH and would spend ceil(1299/40) = 33 blocks to hold
// four records. It is the natural MLAB shape: ceil(WIDTH/20) LUTRAM blocks per
// column, with the read mux replaced by the array's own address decode. So the
// plane lives in `prim_ram_mlab` instances and every other field stays in
// flops, where the scan logic needs it.
//
// THE CONTROL COLUMN IS REPLICATED; THE PAYLOAD COLUMNS ARE NOT. An MLAB is
// simple-dual-port only (no true dual port on this block — prim_ram_mlab
// artifact 4), and the control column has TWO independent readers that must
// both be served every cycle: the entry-read port and the always-published
// drain candidate. Replication is LUTRAM's standard answer and is cheap here in
// a way it never is on an M10K, because the cost is linear in LABs rather than
// quantized to a block. Both control banks take the SAME allocate write, so
// their contents are identical at every instant and neither is authoritative.
// THE INVARIANT IS POSITIONAL, CHECKED BY NOTHING: it holds because the two
// port maps name the SAME three write signals, and a one-sided edit would
// diverge the drain record from the entry-read record silently.
//   The payload columns have ONE reader — the drain replay — so they are not
// replicated. The entry-read port is the FILL FSM's and the PRIMARY drain
// replay's, and a chain primary is always a LOAD (§5.3: a store miss either
// writes around, allocating nothing, or chains as a secondary), so the record
// that port returns is replayed as a GATHER and its payload is don't-care. That
// is the whole reason the entry-read side costs a control column and nothing
// else.
//
// THE READS ARE ASYNCHRONOUS. The control banks' `rdata` stands exactly where
// the combinational AND-OR mux stood: the flop that publishes the record is the
// same flop, with the same enable, on the same cycle, so the lookup is a
// COMBINATIONAL ELEMENT INSIDE one cycle and not a boundary. The payload
// columns' read goes one step further and leaves the unit UNREGISTERED, on
// `pay_rd_data` — the class prim_ram_mlab exists to sell (a settled index in, a
// combinational lookup, the consumer's flop out). It adds no cycle and is not a
// stage.
//   THE PAYLOAD READ FACE IS THE UNIT'S ONLY NOT-REGISTERED-FORWARD BOUNDARY,
// and it is not registered on EITHER side: `pay_rd_data` out, and `pay_rd_idx` /
// `pay_rd_beat` in, which the controller drives as a COMBINATIONAL SELECT OF
// FLOPS rather than as a flop output (the live command rank on the grant cycle,
// the register that grant loaded afterwards). Neither carries a `_q` suffix, and
// both port comments carry the classification. The window over which the address
// is meaningful is the replay, not the cycle — see the input contract.
//
// THE PAYLOAD READ ADDRESS IS THE DRAIN'S, NOT THE CANDIDATE'S. `pay_rd_idx`
// is presented by the controller from the index its ARRAY COMMAND RANK captured
// at the drain's load, held for the four cycles the replay consumes. That is
// deliberate and load-bearing: the always-published candidate names the
// LOWEST-INDEX chain head, which can move to another chain the moment some
// other entry is released, and a payload streamed off a moving index would mix
// two entries' store words. Reading it at the index the drain OWNS makes the
// stream's stability a property of the rank rather than of the pick.
//
// SAME-ADDRESS READ-DURING-WRITE — the wrapper's input contract, discharged,
// per column kind:
//   CONTROL. The only write is an allocate, and it targets the FREE slot the
//   pick chose: `free_oh` is `~valid_q` isolated, so the row written is not
//   valid at the start of the cycle. Every read whose value is CAPTURED targets
//   a VALID row — the entry-read register loads only under `erd_req_valid_q`,
//   whose index names a live entry by input contract, and the candidate
//   register loads only under `drain_hit`, whose index comes from `sec_head` =
//   `valid_q` ANDed with the head test. Valid and free are disjoint, so a
//   CAPTURED read is never a collision. On a cycle a bank's result is NOT
//   captured its address is a don't-care and may name the row being written;
//   `rdata` is undefined for that cycle and nothing consumes it, which is
//   precisely the allowance the wrapper's other consumer takes for an empty
//   write queue's head read.
//   PAYLOAD. Here the write DOES target a live row — the store secondary that
//   just allocated — so the disjointness above does not carry, and the argument
//   is a SCHEDULE one instead. A column write happens only in the PAY_COLS
//   cycles following an allocate; the entry it fills cannot be drained inside
//   that window, because a freshly chained secondary is not even a chain head
//   until its predecessor is released, the candidate that would offer it is
//   published a cycle behind the file, and the controller's rank costs another.
//   The read is therefore always of an entry whose burst finished cycles ago.
//
// POWER-UP. `prim_ram_mlab` models an all-zero array but forbids depending on
// it (its AMBIGUITY 2). No reader needs the allowance. The control banks
// capture only at indices whose valid bit is set, and an entry's valid bit and
// its control column are written on the same edge. The payload columns are read
// only for a STORE secondary's replay, whose four columns its own allocate
// burst wrote; a LOAD secondary's replay reads them too, because the read is
// unconditional, but its GATHER consumes nothing from the pin.
//
// ---------------------------------------------------------------------
// THE CYCLE CONTRACT — the schedule this unit is pinned to
//
// Writing N for the cycle a command is PRESENTED (the cycle it stands on the
// controller's flop outputs):
//
//   ALLOCATE.  Presented at N with `alloc_valid_q`. The free-slot pick, the
//     same-line scan and the chain link all resolve against the file state at
//     the START of N and commit at the edge ending N, so the new entry is part
//     of the file from N+1. `alloc_done_q` / `alloc_idx_q` /
//     `alloc_secondary_q` publish at N+1, and for a PRIMARY the external read
//     request stands on `rd_req_*_q` at N+1 as well — the same cycle the sim's
//     registered request slot delivers it, so the miss→fetch path carries NO
//     divergence.
//   RELEASE.   Presented at N with `rel_valid_q`; the entry is free from N+1.
//     A slot freed at N is NOT reusable at N (the pick reads the state at the
//     start of N), which is §5.3.1's registered-file rule verbatim. EVERY
//     entry — primary and secondary alike — is released at ITS OWN DRAIN
//     (§5.3.1): a primary's metadata is what its drain replays with, so it
//     cannot free at install. The controller presents the release one cycle
//     after that drain's GRANT, which is where the lane↔line port latches the
//     operand record — the last cycle anything reads the entry.
//   ENTRY READ. Presented at N with `erd_req_valid_q` / `erd_req_idx_q`; the
//     record stands on `erd_*_q` at N+1.
//   FILL RECEIPT. The transport presents one fill BEAT per cycle. The LAST
//     beat of a matching in-range id, presented at N, sets `fill_ready_q[id]`
//     from N+1; it stays set until the entry is released. The receipt is never
//     refused and never depends on anything the controller is doing.
//   DRAIN CANDIDATE. `drain_*_q` is recomputed every cycle from the committed
//     file and published one cycle behind it: a secondary that becomes the
//     head of its chain at N is offered at N+1.
//
// THE ONE BACKWARD WIRE IS `alloc_full` (§5.3.1's `MSHR_FULL`): asserted when
// no entry is free in the state at the start of the cycle. It is COMBINATIONAL
// and not qualified by `alloc_valid_q`, so the controller can interrogate it
// for a hypothetical miss the same cycle it would present one — which is what
// makes `MSHR_FULL` a one-cycle stall rather than a two-cycle round trip
// (`l1_tag_array`'s `cmd_stall` is its sibling, and the same argument applies:
// a registered refusal would cost the retry a second cycle the timing model
// does not charge). Because the pick reads committed state, a file that frees
// its last-but-one entry at N still reports full at N — the extra `MSHR_FULL`
// cycle §5.3.1 calls out by name.
//
// ---------------------------------------------------------------------
// SAME-LINE MERGING AND THE CHAIN
//
// On an allocate the unit compares `alloc_line_addr_q` against every VALID
// entry's line address — NUM_MSHRS parallel comparators, §5.3.1's linear scan
// as combinational width. A match makes the new entry a SECONDARY (no external
// read; it inherits the primary's fetch) linked onto the CHAIN TAIL, the
// matching entry whose successor field is empty. No match makes it a PRIMARY
// that starts a new chain and issues the fetch.
//
// THE SCAN'S RESULT IS ALSO PUBLISHED, as `alloc_merge`, in the `alloc_full`
// idiom: a function of the file and of `alloc_line_addr_q` alone, so it can be
// interrogated for a hypothetical miss. §5.3's store-miss fork is why — a
// store miss chains only if a same-line fill is in flight and otherwise writes
// around, and that decision has to be made BEFORE anything is committed,
// because a store that allocated a primary would issue an external read no
// undo can recall. The alternative is a second copy of the line addresses in
// the controller, which is the one thing this file exists to be the single
// home of.
//
// `next_in_chain` is stored as {`next_valid_q`, `next_oh_q`} — a successor
// bit plus a ONE-HOT successor index — rather than as the binary index plus
// the sentinel §5.3.1's table describes; the reasoning is at the field itself.
//
// THE CHAIN HEAD IS DERIVED, NOT STORED. A secondary is the head of its chain
// exactly when no valid entry points at it — which is the sim's own
// head-detection scan in `drain_secondary_chain_head`, here as
// NUM_MSHRS x NUM_MSHRS bits of AND-OR. Storing a head pointer instead would
// be state the sim does not have, and therefore state that could disagree with
// it. The sim additionally screens a candidate on the tag array (resident,
// matching tag, pinned) and moves to the next candidate if that fails; this
// unit publishes ONE candidate — the lowest-index chain head — because that
// screen can never fail for a chain head: a secondary becomes the head only
// when its predecessor is freed, which happens at the primary's install (which
// installs the tag and sets the chain pin) or at an earlier secondary's drain
// (which leaves the pin set unless it was the last), and a pinned set cannot
// be evicted from under it. The controller still applies the screen — it is
// the controller's own architectural check — and a candidate it refuses simply
// waits, exactly as a resource-blocked drain does in the sim.
//
// ---------------------------------------------------------------------
// THE REGISTERED FILE AND THE `find_chain_tail` INVARIANT
//
// §5.3.1: "no command reaches `find_chain_tail` in a cycle a primary for its
// set is freed, so a fresh miss can never chain onto a just-freed primary".
// The hazard it names is exact: the file is registered, so an entry freed this
// cycle is still a legal chain tail to a same-cycle scan; a miss that linked
// onto a primary being freed would produce a secondary whose predecessor never
// existed, on a set whose chain pin was computed from the pre-link successor
// field and is therefore CLEAR — an orphan that never drains.
//
// THIS UNIT HONORS THE INVARIANT BY CONTRACT, and one argument now discharges
// it for every entry: EVERY release belongs to a drain, and a drain only runs
// on a line that is RESIDENT — its own install put it there, and the chain pin
// (§5.3.1) holds it there through the release and past it, since the pin is
// cleared no earlier than the last member's own drain. A
// command to a resident line HITS in the tag array and never reaches the miss
// path, so an allocate and a same-line release cannot coincide. (The install
// cycle itself is covered independently: `l1_tag_array`'s `cmd_stall` refuses
// any command presented on a cycle an install targets its set, and same line
// implies same set.)
//
// Together: an allocate command and a release command NEVER name the same
// line. The cheap belt-and-braces — suppressing the tail match on an entry
// being released this cycle — is deliberately NOT taken, for the reason
// `l1_tag_array` does not bypass its install: it would turn an unreachable
// state into a REACHABLE one with different behavior (a redundant primary
// fetch of a line already being installed) and quietly diverge from the timing
// model in a corner no gate would then be watching.
//
// ---------------------------------------------------------------------
// THE FILL RECEIPT — a bit per entry, and NOT the data
//
// The transport (`lsu_mem_if`) forwards a fetched line as LINE_BEATS separate
// beat presentations, deliberately, so that no quarter of it is ever widened
// into a line on the way to the array (its header's METADATA / DATA SPLIT).
// The beats themselves go to `l1_fill_skid`, which stages them in block RAM
// until the controller installs them; what lands HERE is one bit per entry —
// §5.3.4's receipt, set by the LAST beat of a matching id.
//
// A LAST BEAT is `fill_beat_idx_q == LINE_BEATS-1`. Beats of one read arrive
// in ascending index order under one id (§5.6.1 in-order returns), so the last
// beat is exactly the cycle the whole line has been staged, which is the
// cycle the entry becomes installable.
//
// IDS OUTSIDE [0, NUM_MSHRS) BELONG TO THE COPY ENGINE (§5.3.4) and are
// ignored here: one range check on the id's high bits, and the presentation
// passes by untouched. That check is why NUM_MSHRS is required to be a power
// of two (guarded at elaboration) — it is a zero-compare on the bits above the
// index, not a magnitude comparison.
//
// THE RECEIPT IS IMMEDIATE AND UNCONDITIONAL; THE INSTALL IS CONTROLLER-PACED.
// Nothing about the controller's state can delay or refuse it, and it stands
// until the entry is released, however long the controller defers the install
// (§5.3.4's deferred-fill window, and §5.3.3's deadlock argument, both depend
// on that being true).
//
// ---------------------------------------------------------------------
// THE READ-REQUEST SLOT LIVES HERE
//
// A primary allocation's external fetch is issued by this unit, not by the
// controller: the request's ID IS the index this unit just picked, so routing
// the index out and the request back would add a cycle to the miss→fetch path
// for no other reason. The sim makes the same call — `process_load`'s miss arm
// calls `mem_if_.set_next_read_request(line_addr, mshr_idx)` directly — and
// the schedules then agree exactly. There is no backward wire on the slot: the
// transport's read path never stalls (its header's BY-CONSTRUCTION LEGALITIES,
// resting on §5.3.4's id uniqueness), which is the same property that lets the
// sim discard the acceptance result.
//
// ---------------------------------------------------------------------
// WHY THE PIN IS NOT HERE
//
// §5.3.1's chain pin is per-SET state over 256 sets; an MSHR is per-LINE state
// over 4 entries. They share no index, no width and no update event, and the
// SIM puts them in different places for the same reason — the pin is a bit of
// `CacheTag`, not a member of `MSHRFile`. It lives in `l1_pin_file`, whose
// commands come from the controller (which is what knows a fill is installing
// this cycle and what this unit's `erd_chained_q` / `drain_last_q` say about
// the chain), never from here. The split also separates two rule-2 risk
// classes for the fit probe: a 4-deep file of very wide records is an
// MLAB/M10K PACKING risk, while a 256-entry set-indexed vector is the P13
// INFERENCE class — one probe assertion over both structures could not say
// which fired.
//
// ---------------------------------------------------------------------
// INPUT CONTRACTS (unguarded — the producer owns them, in the `lsu_mem_if`
// tradition: a structure that silently absorbs a contract violation is a
// structure whose bugs surface far from their cause)
//
//   - `alloc_valid_q` is presented only on a cycle `alloc_full` is low. There
//     is no internal refusal and no queue: a presented allocate always lands.
//   - An allocate and a release never name the same LINE on one cycle (see THE
//     REGISTERED FILE AND THE `find_chain_tail` INVARIANT).
//   - `rel_valid_q` names a VALID entry, and every entry is released exactly
//     once, at the completion of its own drain (a primary's included).
//   - At most one allocate, one release and one entry read are presented per
//     cycle. §5.3's one-command-per-cycle cache face is what makes that true;
//     the sim's `MSHRFile::allocate` carries the identical invariant.
//   - A payload column write belongs to the MOST RECENT allocate: this unit
//     addresses it with `alloc_idx_q` and takes no index on the face. The
//     controller therefore starts a burst on the cycle after an allocate and
//     finishes it before the next one; §5.3's client cadence — no two allocates
//     closer than PAY_COLS + 1 cycles — is what makes that possible, and a
//     burst that spanned two allocates would write the second entry's rows.
//   - Each column of a burst is written at most once, under a beat index in
//     [0, PAY_COLS).
//   - `pay_rd_idx` BINDS ONLY INSIDE A REPLAY WINDOW — the PAY_COLS cycles
//     grant .. grant+PAY_COLS-1 of a store secondary's drain. Across those
//     cycles it names a VALID entry whose payload columns are complete and holds
//     still, so the four values the consumer captures come from one entry; the
//     controller's array command rank is what owns the index (see THE PAYLOAD
//     READ ADDRESS IS THE DRAIN'S). OUTSIDE a window the contract says nothing:
//     the address parks on whatever index the last window left, which may name a
//     released or reallocated entry, and `pay_rd_data` is uncaptured and
//     undefined. That is exactly the presented-but-unused read
//     `prim_ram_mlab`'s artifact-4 obligation excuses — it "binds only reads
//     whose value is CAPTURED" — so a parked address colliding with a column
//     write is not a violation.
//   - `fill_beat_*_q` presents at most one beat per cycle, delivers exactly
//     LINE_BEATS beats in ascending index order per outstanding read, and
//     never starts a second line for an id whose first is unreleased
//     (§5.3.4's id uniqueness).
//   - Every input group is a flop output and is low during reset.
module l1_mshr #(
    // MSHR entries. Must be a power of two (the id range check). Defaults to
    // the transport's own id-space bound so the two cannot drift.
    parameter int unsigned NUM_MSHRS  = lsu_pkg::NUM_MSHRS,
    // Byte-address width on the external-memory port.
    parameter int unsigned ADDR_W     = lsu_pkg::ADDR_W,
    // Bytes per cache line; fixes the line-address width and the request
    // address's zero offset field.
    parameter int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES,
    // Transport read-id width (§5.3.4 — this unit owns [0, NUM_MSHRS)).
    parameter int unsigned MEM_ID_W   = lsu_pkg::MEM_ID_W,
    // Beats a fetched line returns in (§5.6.1). Must be a power of two and at
    // least two; the LAST beat is what sets the receipt.
    parameter int unsigned LINE_BEATS = lsu_pkg::LINE_BEATS,
    // Opaque per-request metadata, stored and returned untouched. See THE
    // ENTRY, AND WHAT THE METADATA COLUMNS ARE for the defaults' derivation:
    // one control column written whole at the allocate, and PAY_COLS store-word
    // columns written and read one beat at a time.
    parameter int unsigned META_CTL_W = 275,
    parameter int unsigned PAY_BEAT_W = 256,
    parameter int unsigned PAY_COLS   = 4
) (
    input  logic                                    clk,
    input  logic                                    rst_n,

    // Allocate in (REGISTERED forward: the cache controller's flop outputs).
    // Presented only while `alloc_full` is low; never refused.
    input  logic                                    alloc_valid_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    alloc_line_addr_q,
    // The same line unmuxed — the coalescer's two slot lines and its seat
    // (`alloc_line_addr_q == alloc_line_sel_q ? hi : lo`). The merge scan
    // compares every entry against both and selects the verdict, so the
    // seat's 2:1 stands behind the comparator bank, not ahead of it; every
    // registered use of the line reads `alloc_line_addr_q`.
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    alloc_line_addr_lo_q,
    input  logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    alloc_line_addr_hi_q,
    input  logic                                    alloc_line_sel_q,
    input  logic                                    alloc_is_store_q,
    input  logic [META_CTL_W-1:0]                   alloc_meta_q,

    // Payload column write in (REGISTERED forward). One store-word beat group
    // per cycle for the entry the LAST allocate took — a STORE secondary's four
    // columns, over the four cycles after its allocate. A load allocation never
    // presents this face and its payload columns stay don't-care.
    input  logic                                    pay_wr_valid_q,
    input  logic [$clog2(PAY_COLS)-1:0]             pay_wr_beat_q,
    input  logic [PAY_BEAT_W-1:0]                   pay_wr_data_q,

    // Allocate result out (REGISTERED forward). One cycle after an accepted
    // allocate. `alloc_secondary_q` is §5.3.1's merge outcome — the
    // controller's `mshr_merged_loads` / `mshr_merged_stores` and the miss
    // trace event's `merged_secondary` are what read it.
    output logic                                    alloc_done_q,
    output logic [$clog2(NUM_MSHRS)-1:0]            alloc_idx_q,
    output logic                                    alloc_secondary_q,

    // Release in (REGISTERED forward). Frees one entry: a primary at its fill
    // install, a secondary at its drain. The slot is reusable from the next
    // cycle, never this one.
    input  logic                                    rel_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]            rel_idx_q,

    // Entry read in (REGISTERED forward). The fill path's port: the controller
    // presents the response id and gets that primary's record one cycle later.
    // The record is all there is — the line itself is in the fill skid.
    input  logic                                    erd_req_valid_q,
    input  logic [$clog2(NUM_MSHRS)-1:0]            erd_req_idx_q,

    // Entry read out (REGISTERED forward). Valid for one cycle, one cycle
    // after the request.
    output logic                                    erd_valid_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    erd_line_addr_q,
    output logic                                    erd_is_store_q,
    output logic                                    erd_secondary_q,
    // 1 = this entry has a successor, so the chain pin its install sets
    // (§5.3.1: EVERY install sets it) outlives this entry's own drain and is
    // cleared later, by the last secondary. 0 = this entry is alone on its
    // chain, so its own drain is what clears the pin.
    output logic                                    erd_chained_q,
    // CONTROL COLUMN ONLY. This port serves the fill FSM and the PRIMARY drain
    // replay, and a primary is always a LOAD, so the record it returns is
    // replayed as a GATHER that consumes no payload (see THE METADATA PLANE).
    output logic [META_CTL_W-1:0]                   erd_meta_q,

    // Secondary-drain candidate out (REGISTERED forward, recomputed every
    // cycle). The lowest-index secondary that heads its chain, with the whole
    // record so a drain needs no second lookup — a chain drains at one entry
    // per cycle and a read round trip would halve that.
    output logic                                    drain_valid_q,
    output logic [$clog2(NUM_MSHRS)-1:0]            drain_idx_q,
    output logic [ADDR_W-$clog2(LINE_BYTES)-1:0]    drain_line_addr_q,
    output logic                                    drain_is_store_q,
    // 1 = this candidate is the LAST entry of its chain, so draining it must
    // CLEAR the chain pin (§5.3.1).
    output logic                                    drain_last_q,
    // CONTROL COLUMN ONLY, for the same reason the rank that consumes it holds
    // no payload: the store words follow one beat at a time on the payload read
    // face below, addressed by the drain rather than by the candidate.
    output logic [META_CTL_W-1:0]                   drain_meta_q,

    // Payload column read in. NOT REGISTERED FORWARD — the second documented
    // exception on this unit's face, beside `pay_rd_data`. The controller drives
    // a COMBINATIONAL SELECT OF FLOPS here (the live command rank on the grant
    // cycle, the register that grant loaded afterwards), so the address is
    // settled early but is not one flop's output. The window it is captured over
    // is the replay: the entry whose replay is in flight, and the column that
    // replay wants this cycle. See the payload read's input contract.
    input  logic [$clog2(NUM_MSHRS)-1:0]            pay_rd_idx,
    input  logic [$clog2(PAY_COLS)-1:0]             pay_rd_beat,

    // Payload column read out. COMBINATIONAL forward — the asynchronous LUTRAM
    // lookup of a registered address that `prim_ram_mlab` exists to sell, so it
    // carries no `_q` suffix (artifact 4's convention). It is not a stage and
    // costs no cycle: the consumer captures it in its own flop the same cycle.
    output logic [PAY_BEAT_W-1:0]                   pay_rd_data,

    // Status out (REGISTERED forward). `fill_ready_q[i]` = entry i's fetch has
    // been captured; `active_q` is the valid vector (the controller's
    // `active_mshr_count` / idle test).
    output logic [NUM_MSHRS-1:0]                    fill_ready_q,
    output logic [NUM_MSHRS-1:0]                    active_q,

    // Backward control (COMBINATIONAL: driven by this unit, read by the cache
    // controller the same cycle). Asserted = no entry is free = §5.3.1's
    // `MSHR_FULL`, blocking. A function of the file's valid vector only — NOT
    // of `alloc_valid_q` — so it can be interrogated for a hypothetical miss,
    // and the controller must not derive `alloc_valid_q` combinationally from
    // anything this unit drives from it, which would loop.
    output logic                                    alloc_full,

    // Backward control (COMBINATIONAL: driven by this unit, read by the cache
    // controller the same cycle). Asserted = the line address presented on
    // `alloc_line_addr_q` MATCHES a valid entry, so an allocation for it would
    // join that line's chain as a SECONDARY rather than start a new one. Like
    // `alloc_full` it is a function of the file and of `alloc_line_addr_q`
    // ONLY — NOT of `alloc_valid_q` — so the controller can interrogate it for
    // a hypothetical miss, which is exactly what §5.3's store-miss fork needs:
    // a store miss must know BEFORE it commits whether it chains (allocate) or
    // writes around (allocate nothing, fetch nothing). Publishing the scan's
    // existing result is strictly cheaper and strictly safer than a second
    // copy of the line addresses in the controller, which could disagree with
    // this one.
    output logic                                    alloc_merge,

    // Backward control (COMBINATIONAL, the companion of `alloc_merge`). The
    // INDEX of the chain tail that allocate would link onto — the entry whose
    // successor field the link would write. Meaningless while `alloc_merge` is
    // low. It exists because "did the chain I am about to close just grow?" is
    // the cache controller's pin-clear question, and answering it by comparing
    // LINE ADDRESSES puts a 25-bit compare and the controller's whole operand
    // mux in one cone; answering it by comparing this index against the entry
    // being released is `$clog2(NUM_MSHRS)` bits of equality off two registers.
    // A merging allocate always links onto the TAIL, so tail-index equality is
    // exactly "the chain closing at that entry gained a member".
    output logic [$clog2(NUM_MSHRS)-1:0]            alloc_tail_idx,

    // External-memory transport face — read request out (REGISTERED forward to
    // `lsu_mem_if`). No backward wire: read acceptance is unconditional.
    output logic                                    rd_req_valid_q,
    output logic [ADDR_W-1:0]                       rd_req_addr_q,
    output logic [MEM_ID_W-1:0]                     rd_req_id_q,

    // External-memory transport face — fill BEAT in (REGISTERED forward,
    // SINGLE PRESENTATION per beat, guaranteed-accept). Only the beat's id and
    // index are read here — the data goes to the fill skid. A LAST beat whose
    // id is in this unit's range sets that entry's receipt; every other
    // presentation passes by untouched.
    input  logic                                    fill_beat_valid_q,
    input  logic [MEM_ID_W-1:0]                     fill_beat_id_q,
    input  logic [$clog2(LINE_BEATS)-1:0]           fill_beat_idx_q
);

    localparam int unsigned IDX_W  = $clog2(NUM_MSHRS);
    localparam int unsigned OFF_W  = $clog2(LINE_BYTES);
    localparam int unsigned LADR_W = ADDR_W - OFF_W;
    localparam int unsigned BEAT_W = $clog2(LINE_BEATS);
    localparam int unsigned PCOL_W = $clog2(PAY_COLS);

    // The last beat index, part-selected rather than cast (apostrophe casts
    // are outside the frontend-intersection subset).
    localparam int unsigned BEATS_M1  = LINE_BEATS - 1;
    localparam logic [BEAT_W-1:0] BEAT_LAST = BEATS_M1[BEAT_W-1:0];

    // Elaboration guards. Static-assert idiom (as in `l1_tag_array`): an
    // instance of a module that does not exist, so a violated guard fails
    // elaboration under the assertion's NAME and costs nothing when it holds.
    localparam int BAD_MSHR_COUNT = ((1 << IDX_W) != NUM_MSHRS) ? 1 : 0;
    localparam int BAD_LINE_BYTES = ((1 << OFF_W) != LINE_BYTES) ? 1 : 0;
    localparam int BAD_ID_WIDTH   = (MEM_ID_W < IDX_W + 1) ? 1 : 0;
    localparam int BAD_LINE_ADDR  = (ADDR_W <= OFF_W) ? 1 : 0;
    localparam int BAD_LINE_BEATS = (((1 << BEAT_W) != LINE_BEATS)
                                     || (LINE_BEATS < 2)) ? 1 : 0;
    // The payload column decode is a shift of a single set bit, so the column
    // count is a power of two for the same reason the entry count is.
    localparam int BAD_PAY_COLS   = (((1 << PCOL_W) != PAY_COLS)
                                     || (PAY_COLS < 2)) ? 1 : 0;
    generate
    if (BAD_MSHR_COUNT != 0) begin : g_mshr_count_guard
        l1_mshr_entry_count_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_LINE_BYTES != 0) begin : g_line_bytes_guard
        l1_mshr_line_bytes_must_be_a_power_of_two u_static_assert ();
    end
    if (BAD_ID_WIDTH != 0) begin : g_id_width_guard
        l1_mshr_transport_id_must_be_wider_than_the_mshr_index u_static_assert ();
    end
    if (BAD_LINE_ADDR != 0) begin : g_line_addr_guard
        l1_mshr_address_must_leave_at_least_one_line_address_bit u_static_assert ();
    end
    if (BAD_LINE_BEATS != 0) begin : g_line_beats_guard
        l1_mshr_line_beats_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    if (BAD_PAY_COLS != 0) begin : g_pay_cols_guard
        l1_mshr_payload_columns_must_be_a_power_of_two_of_at_least_two u_static_assert ();
    end
    endgenerate

    // A one-hot with a single set bit, used to isolate the lowest set bit of a
    // mask (`m & (~m + ONE)`) — the free-slot and drain-candidate picks.
    localparam logic [NUM_MSHRS-1:0] ONE_M = {{(NUM_MSHRS-1){1'b0}}, 1'b1};
    // The same, over the payload column space — the column decoders' seed.
    localparam logic [PAY_COLS-1:0]  ONE_C = {{(PAY_COLS-1){1'b0}}, 1'b1};

    // ---- the file -----------------------------------------------------------
    // The narrow, DECODED fields — everything the allocation scan, the chain
    // derivation and the receipt read. Flat packed vectors with per-entry
    // decoded writes, not unpacked arrays: the flat form is what P13
    // established as the shape a variable-index structure has to take to stay
    // in fabric, and the P20 probe's `m10k == 0` is what checks it here. The
    // opaque `META_W` field is NOT among them — it lives in the LUTRAM banks
    // below (THE METADATA PLANE), which cost LABs and no M10K, so the probe's
    // assertion covers them unchanged. Only `valid_q` and `fill_ready_q` carry
    // a reset; every payload field is qualified by one of them (see the
    // no-reset tags).
    logic [NUM_MSHRS-1:0]          valid_q;
    logic [NUM_MSHRS-1:0]          is_store_q;
    logic [NUM_MSHRS-1:0]          is_secondary_q;
    logic [NUM_MSHRS-1:0]          next_valid_q;
    logic [NUM_MSHRS*NUM_MSHRS-1:0] next_oh_q;
    logic [NUM_MSHRS*LADR_W-1:0]   line_addr_q;

    assign active_q = valid_q;

    // ---- allocation: the free-slot pick and the same-line scan --------------
    // `alloc_full` is the file's committed valid vector and nothing else, so
    // the controller reads it the same cycle it would present a miss.
    logic [NUM_MSHRS-1:0] free_mask;
    logic [NUM_MSHRS-1:0] free_oh;

    assign alloc_full = &valid_q;
    assign free_mask  = ~valid_q;
    // Lowest free index — the sim's ascending scan in `MSHRFile::allocate`.
    assign free_oh    = free_mask & (~free_mask + ONE_M);

    // §5.3.1's linear same-line scan, as NUM_MSHRS parallel comparators. The
    // TAIL is the matching entry with no successor; a chain has exactly one,
    // and isolating the lowest keeps the encode deterministic without leaning
    // on that (the sim returns its first match in index order).
    logic [NUM_MSHRS-1:0] tail_match;
    logic [NUM_MSHRS-1:0] tail_oh;
    logic                 tail_hit;

    always_comb begin
        tail_match = '0;
        for (int unsigned e = 0; e < NUM_MSHRS; e++) begin
            tail_match[e] = valid_q[e] && !next_valid_q[e] &&
                            (alloc_line_sel_q
                             ? (line_addr_q[e*LADR_W +: LADR_W] == alloc_line_addr_hi_q)
                             : (line_addr_q[e*LADR_W +: LADR_W] == alloc_line_addr_lo_q));
        end
    end

    assign tail_oh  = tail_match & (~tail_match + ONE_M);
    assign tail_hit = |tail_match;

    // The scan's result, published for interrogation (see `alloc_merge`'s port
    // comment). A chain has exactly one tail and every member carries the same
    // line address, so "the tail matches" and "some valid entry holds this
    // line" are the same predicate.
    assign alloc_merge = tail_hit;

    // ---- the chain-head derivation (the drain candidate) --------------------
    // A secondary heads its chain when no valid entry points at it. The
    // pointer test is a bare one-hot bit because `next_oh_q` is one-hot: the
    // sim's extra `cache_line_addr` equality is redundant — a successor link
    // is only ever written between entries of the same line.
    logic [NUM_MSHRS-1:0] pointed_at;
    logic [NUM_MSHRS-1:0] sec_head;
    logic [NUM_MSHRS-1:0] drain_oh;
    logic                 drain_hit;

    always_comb begin
        pointed_at = '0;
        sec_head   = '0;
        for (int unsigned t = 0; t < NUM_MSHRS; t++) begin
            for (int unsigned u = 0; u < NUM_MSHRS; u++) begin
                if (u != t) begin
                    pointed_at[t] = pointed_at[t] |
                                    (valid_q[u] && next_valid_q[u] &&
                                     next_oh_q[u*NUM_MSHRS + t]);
                end
            end
            sec_head[t] = valid_q[t] && is_secondary_q[t] && !pointed_at[t];
        end
    end

    assign drain_oh  = sec_head & (~sec_head + ONE_M);
    assign drain_hit = |sec_head;

    // ---- one-hot to binary --------------------------------------------------
    // Bit b of the index is the OR of every one-hot position whose ordinal has
    // that bit set. The ordinal test folds at elaboration, so no width-mixed
    // comparison against an integer constant appears anywhere.
    logic [IDX_W-1:0] free_idx;
    logic [IDX_W-1:0] drain_idx;
    logic [IDX_W-1:0] tail_idx;

    always_comb begin
        free_idx  = '0;
        drain_idx = '0;
        tail_idx  = '0;
        for (int unsigned b = 0; b < IDX_W; b++) begin
            for (int unsigned k = 0; k < NUM_MSHRS; k++) begin
                if (((k >> b) & 32'd1) != 32'd0) begin
                    free_idx[b]  = free_idx[b]  | free_oh[k];
                    drain_idx[b] = drain_idx[b] | drain_oh[k];
                    tail_idx[b]  = tail_idx[b]  | tail_oh[k];
                end
            end
        end
    end

    // The tail the scan found, published beside `alloc_merge` (see its port
    // comment): WHICH entry a merging allocate would link onto, not just that
    // one exists. Meaningless while `alloc_merge` is low.
    assign alloc_tail_idx = tail_idx;

    // ---- binary to one-hot --------------------------------------------------
    // A shift of a single set bit: a decoder, width-safe on both sides, and no
    // comparison against an integer constant.
    logic [NUM_MSHRS-1:0] rel_oh;
    logic [NUM_MSHRS-1:0] erd_oh;
    logic [NUM_MSHRS-1:0] fill_oh;

    assign rel_oh = (ONE_M << rel_idx_q)     & {NUM_MSHRS{rel_valid_q}};
    assign erd_oh = (ONE_M << erd_req_idx_q) & {NUM_MSHRS{erd_req_valid_q}};

    // ---- the fill receipt: last beat, in range (§5.3.4) ---------------------
    // Ids in [NUM_MSHRS, NUM_MSHRS + copy_engine_max_inflight) name copy-engine
    // line buffers and pass by untouched. NUM_MSHRS is a power of two, so the
    // range test is a zero-compare on the bits above the index — the same
    // compare `l1_fill_skid` applies to the same wires, and the two copies
    // must agree on the range convention ([0, NUM_MSHRS) = L1, above = copy
    // engine). Only the beat that COMPLETES a line sets a receipt: earlier
    // beats are staged in the fill skid and mean nothing to this file.
    logic                 fill_mine;
    logic [IDX_W-1:0]     fill_idx;

    assign fill_mine = fill_beat_valid_q
                       && (fill_beat_id_q[MEM_ID_W-1:IDX_W] == '0)
                       && (fill_beat_idx_q == BEAT_LAST);
    assign fill_idx  = fill_beat_id_q[IDX_W-1:0];
    assign fill_oh   = (ONE_M << fill_idx) & {NUM_MSHRS{fill_mine}};

    // ---- per-entry state ----------------------------------------------------
    // One block per entry, decoded by the one-hots above. Allocation and
    // release cannot name the same entry (the pick reads committed state, so a
    // slot being released is still valid and is not picked); allocation and the
    // chain link cannot either (the tail is a valid entry, the allocation
    // target a free one).
    genvar e;
    generate
    for (e = 0; e < NUM_MSHRS; e++) begin : g_entry
        logic take;
        logic link;
        assign take = alloc_valid_q && free_oh[e];
        assign link = alloc_valid_q && tail_hit && tail_oh[e];

        always_ff @(posedge clk) begin
            if (!rst_n) begin
                valid_q[e] <= 1'b0;
            end else if (take) begin
                valid_q[e] <= 1'b1;
            end else if (rel_oh[e]) begin
                valid_q[e] <= 1'b0;
            end
        end

        // no-reset: every field below is read only while valid_q[e] (reset) is
        // set, and each is written in full by the allocation that sets it. The
        // successor pair is the one exception to "written once": an allocation
        // clears it and a later same-line allocation links it, both under the
        // same validity qualifier.
        always_ff @(posedge clk) begin
            if (take) begin
                is_store_q[e]                    <= alloc_is_store_q;
                is_secondary_q[e]                <= tail_hit;
                line_addr_q[e*LADR_W +: LADR_W]  <= alloc_line_addr_q;
            end
        end

        always_ff @(posedge clk) begin
            if (take) begin
                next_valid_q[e]                        <= 1'b0;
                next_oh_q[e*NUM_MSHRS +: NUM_MSHRS]    <= '0;
            end else if (link) begin
                next_valid_q[e]                        <= 1'b1;
                next_oh_q[e*NUM_MSHRS +: NUM_MSHRS]    <= free_oh;
            end
        end

        // The §5.3.4 receipt. Setting it is unconditional and immediate; it
        // stands until the entry is released, however long the controller
        // defers the install.
        always_ff @(posedge clk) begin
            if (!rst_n) begin
                fill_ready_q[e] <= 1'b0;
            end else if (fill_oh[e]) begin
                fill_ready_q[e] <= 1'b1;
            end else if (rel_oh[e]) begin
                fill_ready_q[e] <= 1'b0;
            end
        end
    end
    endgenerate

    // ---- the metadata plane: LUTRAM columns ---------------------------------
    // The opaque record, out of flops and into MLABs (see THE METADATA PLANE in
    // the header for the shape argument, the read-during-write discharge and
    // the power-up discharge). Two REPLICATED control banks, because an MLAB has
    // one read port and the control column has two readers; PAY_COLS payload
    // columns with one reader each, addressed by the drain that is replaying
    // them.
    //
    // The control write enable is the allocate that actually TAKES a slot — the
    // `take` term of the per-entry blocks with the entry decode factored out.
    // Gating it on `!alloc_full` costs one AND and makes the write EXACTLY as
    // conditional as the flop array's was, so the read-during-write argument
    // does not have to lean on the `alloc_full` input contract being honored.
    logic                  meta_wen;
    logic [META_CTL_W-1:0] erd_ctl_rd;
    logic [META_CTL_W-1:0] drain_ctl_rd;

    assign meta_wen = alloc_valid_q && !alloc_full;

    // Control bank 0 — the entry-read port's. `erd_req_idx_q` is the presented
    // request index (a flop output of the controller), so the lookup sits
    // between that register and this unit's own entry-read rank: same cycle in,
    // same rank out, N -> N+1 exactly as the AND-OR mux it replaces.
    // KEEP THE TWO CONTROL BANKS ADJACENT: their write ports must name the same
    // three signals, and nothing checks it (the bank-equality SVA is an owed
    // item at settle with the rest of this unit's ladder).
    prim_ram_mlab #(
        .WIDTH (META_CTL_W),
        .DEPTH (NUM_MSHRS)
    ) u_meta_ctl_erd (
        .clk   (clk),
        .wen   (meta_wen),
        .waddr (free_idx),
        .wdata (alloc_meta_q),
        .raddr (erd_req_idx_q),
        .rdata (erd_ctl_rd)
    );

    // Control bank 1 — the drain candidate's. `drain_idx` is the combinational
    // pick off the committed file, which is what the candidate rank has always
    // latched its record from; the lookup joins that same cone one element
    // deeper and terminates at the same rank on the same cycle.
    prim_ram_mlab #(
        .WIDTH (META_CTL_W),
        .DEPTH (NUM_MSHRS)
    ) u_meta_ctl_drain (
        .clk   (clk),
        .wen   (meta_wen),
        .waddr (free_idx),
        .wdata (alloc_meta_q),
        .raddr (drain_idx),
        .rdata (drain_ctl_rd)
    );

    // The payload columns. Each holds one eight-lane store-word group for every
    // entry; the write decode picks the column a burst beat names, and the read
    // decode picks the column the replay wants this cycle. Both decodes are a
    // shift of a single set bit, not a magnitude compare (the `rel_oh` idiom).
    logic [PAY_COLS-1:0]            pay_wr_col_oh;
    logic [PAY_COLS-1:0]            pay_rd_col_oh;
    logic [PAY_COLS*PAY_BEAT_W-1:0] pay_col_rd;

    assign pay_wr_col_oh = (ONE_C << pay_wr_beat_q) & {PAY_COLS{pay_wr_valid_q}};
    assign pay_rd_col_oh = ONE_C << pay_rd_beat;

    genvar c;
    generate
    for (c = 0; c < PAY_COLS; c++) begin : g_pay_col
        prim_ram_mlab #(
            .WIDTH (PAY_BEAT_W),
            .DEPTH (NUM_MSHRS)
        ) u_meta_pay (
            .clk   (clk),
            .wen   (pay_wr_col_oh[c]),
            // The burst belongs to the LAST allocate, which is the index this
            // unit already registered for its own result port — so the face
            // carries no index of its own (see INPUT CONTRACTS).
            .waddr (alloc_idx_q),
            .wdata (pay_wr_data_q),
            .raddr (pay_rd_idx),
            .rdata (pay_col_rd[c*PAY_BEAT_W +: PAY_BEAT_W])
        );
    end
    endgenerate

    // The column select, defaulted rather than left don't-care: the read is
    // unconditional and the X policy forbids an undriven cone leaving the unit.
    always_comb begin
        pay_rd_data = '0;
        for (int unsigned k = 0; k < PAY_COLS; k++) begin
            if (pay_rd_col_oh[k]) begin
                pay_rd_data = pay_col_rd[k*PAY_BEAT_W +: PAY_BEAT_W];
            end
        end
    end

    // ---- allocate result and the external read request ----------------------
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            alloc_done_q   <= 1'b0;
            rd_req_valid_q <= 1'b0;
        end else begin
            alloc_done_q   <= alloc_valid_q;
            rd_req_valid_q <= alloc_valid_q && !tail_hit;
        end
    end

    // no-reset: alloc_idx_q / alloc_secondary_q are read only while
    // alloc_done_q (reset) is set, and rd_req_addr_q / rd_req_id_q only while
    // rd_req_valid_q (reset) is set. Both groups load from the same accepted
    // allocate, so one enable serves them. The request address is the line
    // address with the offset field zeroed — the transport's alignment
    // contract, restated at its producer.
    always_ff @(posedge clk) begin
        if (alloc_valid_q) begin
            alloc_idx_q       <= free_idx;
            alloc_secondary_q <= tail_hit;
            rd_req_addr_q     <= {alloc_line_addr_q, {OFF_W{1'b0}}};
            rd_req_id_q       <= {{(MEM_ID_W-IDX_W){1'b0}}, free_idx};
        end
    end

    // ---- the entry read port ------------------------------------------------
    // One-hot AND-OR over the narrow fields plus bank 0's asynchronous lookup,
    // both registered into one rank — the same read shape `l1_data_array` uses,
    // and the reason this port costs a cycle: a combinational forward path out
    // of a module is forbidden by the tree's discipline, and putting the mux in
    // the controller would only move it. METADATA ONLY: the primary's record is
    // what its drain replays with, and the drain reads the line out of the
    // ARRAY, so nothing wide travels here but `META_W`.
    logic [LADR_W-1:0] erd_line_addr_mux;
    logic              erd_is_store_mux;
    logic              erd_secondary_mux;
    logic              erd_chained_mux;

    always_comb begin
        erd_line_addr_mux = '0;
        erd_is_store_mux  = 1'b0;
        erd_secondary_mux = 1'b0;
        erd_chained_mux   = 1'b0;
        for (int unsigned k = 0; k < NUM_MSHRS; k++) begin
            if (erd_oh[k]) begin
                erd_line_addr_mux = erd_line_addr_mux |
                                    line_addr_q[k*LADR_W +: LADR_W];
                erd_is_store_mux  = erd_is_store_mux  | is_store_q[k];
                erd_secondary_mux = erd_secondary_mux | is_secondary_q[k];
                erd_chained_mux   = erd_chained_mux   | next_valid_q[k];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            erd_valid_q <= 1'b0;
        end else begin
            erd_valid_q <= erd_req_valid_q;
        end
    end

    // no-reset: the entry-read rank is read only while erd_valid_q (reset) is
    // set, and is loaded in full by every presented request.
    always_ff @(posedge clk) begin
        if (erd_req_valid_q) begin
            erd_line_addr_q <= erd_line_addr_mux;
            erd_is_store_q  <= erd_is_store_mux;
            erd_secondary_q <= erd_secondary_mux;
            erd_chained_q   <= erd_chained_mux;
            erd_meta_q      <= erd_ctl_rd;
        end
    end

    // ---- the drain candidate rank -------------------------------------------
    // Recomputed every cycle: the candidate is a pure function of the file, so
    // it needs no request port and the controller never waits for it. It costs
    // one cycle of latency behind the file. The FILE promotes the next chain
    // member the cycle an entry releases; the OFFER lags that by this rank's
    // one cycle, so a controller consuming back-to-back must account for the
    // candidate still naming the entry it released last cycle — the record
    // travelling with the candidate is what lets it act on an offer without a
    // second file access, not a promise that offers arrive one per cycle.
    logic [LADR_W-1:0] drain_line_addr_mux;
    logic              drain_is_store_mux;
    logic              drain_last_mux;

    always_comb begin
        drain_line_addr_mux = '0;
        drain_is_store_mux  = 1'b0;
        drain_last_mux      = 1'b0;
        for (int unsigned k = 0; k < NUM_MSHRS; k++) begin
            if (drain_oh[k]) begin
                drain_line_addr_mux = drain_line_addr_mux |
                                      line_addr_q[k*LADR_W +: LADR_W];
                drain_is_store_mux  = drain_is_store_mux | is_store_q[k];
                drain_last_mux      = drain_last_mux     | (~next_valid_q[k]);
            end
        end
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            drain_valid_q <= 1'b0;
        end else begin
            drain_valid_q <= drain_hit;
        end
    end

    // no-reset: the candidate rank is read only while drain_valid_q (reset) is
    // set, and is loaded in full on every cycle a candidate exists.
    always_ff @(posedge clk) begin
        if (drain_hit) begin
            drain_idx_q       <= drain_idx;
            drain_line_addr_q <= drain_line_addr_mux;
            drain_is_store_q  <= drain_is_store_mux;
            drain_last_q      <= drain_last_mux;
            drain_meta_q      <= drain_ctl_rd;
        end
    end

endmodule
