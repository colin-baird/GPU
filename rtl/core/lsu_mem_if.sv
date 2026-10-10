// lsu_mem_if — the SM-side external-memory transport (spec §5.3.3, §5.3.4,
// §5.6). This is the module whose SM face MIRRORS the C++ simulator's
// `ExternalMemoryInterface` surface as an RTL module boundary: registered
// request slots, a combinational-backward write stall, a combinational peek at
// the shared read slot, and a show-ahead read-response queue with a client pop.
// Everything below the face — the read-ordering screen, arbitration, the
// pending-address pairing, the burst engine's beat source — is transport
// internals the sim does not model.
//
// It sits between the L1 / copy-engine clients and `mem_bus_wrapper` (the one
// module that speaks Avalon-MM, §5.6.1). Swapping the bus wrapper leaves this
// module untouched; swapping the client leaves it untouched too.
//
// SIM COUNTERPART: `ExternalMemoryInterface` / `FixedLatencyMemory`
// (sim/include/gpu_sim/timing/memory_interface.h). The mapping is exact by
// design — this boundary is where L3 lockstep against `FixedLatencyMemory`
// begins:
//
//   set_next_read_request(addr, id)   -> rd_req_valid_q / _addr_q / _id_q
//   next_read_request_staged()        -> rd_slot_staged      (see AMBIGUITY 1)
//   set_next_write_request(addr)      -> wr_req_valid_q / _addr_q / _data_q
//                                        / _be_q
//   next_request_stall()              -> wr_req_stall
//   current_has_response()            -> rd_resp_valid_q
//   current_response_front()          -> rd_resp_id_q / rd_resp_addr_q
//   stage_response_pop()              -> rd_resp_pop
//
// The sim's `MemoryResponse` carries no line data (the timing model is
// tag-only), so it has no counterpart for `fill_beat_*` — see THE METADATA /
// DATA SPLIT below, which is what lets this transport match the sim's data-free
// queue contract without buffering MAX_READ_IDS whole lines of payload. The sim's separate
// write-completion channel has no counterpart either: Avalon-MM posts writes,
// so the design synthesizes no write response (§5.6.1) and the cache keeps no
// per-write accounting (§5.3.1 — a write pins nothing).
//
// ---------------------------------------------------------------------
// THE WRITE QUEUE IS THE §5.3.2 WRITE BUFFER
//
// These are one physical structure, not two. WRITE_Q holds the masked store
// records the cache stages — line address + 128 bytes of line data + 128 byte
// enables — and `wr_req_stall` IS `WRITE_BUFFER_FULL`. EVERY record staged
// here is masked to the bytes its store's lanes named — store hit,
// written-around store miss and store-secondary drain alike — because the
// cache assembles it from the array's compose tap (§5.3.2). The record's data
// and enables are sliced BY BEAT on the way out (see THE HEAD-HOLD BEAT
// SOURCE), which is the form the Avalon burst wants and the reason the
// record's shape is `LINE_BEATS x {AVL_DATA_W data, AVL_BE_W enables}`.
//
// THE RECORDS LIVE IN A LUTRAM RING; THE QUEUE'S CONTROL DOES NOT MOVE. A
// 4-deep file of ~1,150-bit records is the worst shape fabric has and the worst
// shape an M10K has (that block prices a word by its WIDTH: ceil(1152/40) = 29
// blocks for four records), and the natural MLAB shape: ceil(WR_REC_W/20)
// LUTRAM blocks. So the PAYLOAD is a `prim_ram_mlab` ring — written at a tail
// pointer on the push, read ASYNCHRONOUSLY at a head pointer — while the
// queue's OCCUPANCY stays exactly where it was, in a `fifo_reg` reduced to its
// control half. `wr_req_stall` is still that instance's `full_q`,
// `wr_q_size_q` is still its `size_q`, `head_valid_q` still says a record is
// available, and the two pointers move on the same push and pop events the
// counter does, so there is one occupancy and one source of truth. The ring
// replaces a head-COMPACTING shift of WR_DEPTH x WR_REC_W flops with two
// pointer counters, so the wide entry-enable fan-out the `EN_REPL` knob exists
// to relieve is gone from this queue entirely (the knob still applies to the
// read-side queues, which flop their payloads).
//
// WHY THE RING IS HAND-ROLLED HERE RATHER THAN A COMMON FIFO (the coding
// standard's discuss-before-forking rule): `fifo_ram`'s contract promises a
// REGISTERED show-ahead head, and a registered head is exactly what this
// conversion must NOT introduce — the schedule-free argument rests on the
// head record being available the same cycle the old `fifo_reg` head flop
// published it, which only the ASYNC LUTRAM read provides. Neither common
// FIFO can serve an async head today. If a second async-head consumer
// appears (the wrapper's header names staging buffers as the standing
// candidate), the ring graduates to `rtl/common/` as the async-head sibling;
// until then the fork is deliberate and this paragraph is its record.
//
// THE LINE ADDRESSES ARE A FIELD OF THAT QUEUE, KEPT SEPARATELY. The
// read-ordering screen below compares the read head against EVERY buffered
// write's line address at once, which no single-read-port structure can serve.
// So the addresses stay in their own head-compacted flop array here, driven by
// the SAME push, pop and insertion index as the record queue and taking its
// occupancy from that queue's `size_q`. That array is narrow — WR_DEPTH x
// LADR_W — so compaction costs nothing there, and keeping it compacted (rather
// than ring-indexed beside the payload) leaves the screen's comparand, its
// thermometer and the head address `req_addr_q` takes bit-for-bit what they
// were.
//
// ---------------------------------------------------------------------
// THE READ-ORDERING SCREEN (§5.3.2, §5.4)
//
// §5.4's same-address store→load guarantee is closed by ORDER AT THE PORT, not
// by residency: a read is never presented to the external port before every
// earlier overlapping write has been presented, and the f2h_sdram port executes
// overlapping requests in the order it receives them (§5.6.1). The second half
// is the port's; the first half is this screen's, and it lives here because
// this is the one place the write buffer and BOTH read requesters meet.
//
// A read head whose LINE ADDRESS matches any buffered write does not win the
// wrapper-face arbitration — the arbiter starts the queued write instead, and
// the read submits once the match clears (one cycle behind the match itself,
// per the registered verdict below). Reads that match nothing keep the
// unconditional read-before-write priority. The comparison covers the
// registered write slot as well as the queue entries, because the cache's
// enqueue and the entry's appearance in WRITE_Q are one event architecturally
// and only the RTL's registered forward edge separates them by a cycle.
//
// THE VERDICT IS REGISTERED, AND IT IS THE ANY-MATCH OR THAT IS REGISTERED.
// The five line-address equalities (the write slot plus WRITE_Q's entries) are
// OR-reduced and the SINGLE resulting bit is flopped into
// {`screen_valid_q`, `screen_match_q`}; the arbiter one cycle later reads only
// that pair. Nothing combinational crosses from a comparator into the take
// terms, so the beat presenter's load enable, the command register's select
// and both queues' enables sit behind flops instead of behind the comparator
// bank. Registering the OR rather than per-entry match bits is what makes the
// verdict HEAD-COMPACTION-IMMUNE: it is a property of the live SET of buffered
// writes, which the compacting shift permutes but does not change, so a pop
// that renumbers entries cannot invalidate it.
//
// VERDICT–HEAD COHERENCE, AND THE WARM-UP CYCLE. A verdict must never be
// applied to a head it was not computed for, so `screen_valid_q` clears on
// every read-queue pop and sets one cycle after a valid head is present. Every
// new read head therefore spends exactly one cycle ineligible while its verdict
// is computed — the accepted +1 cycle on each read submission, and the price of
// the cut.
//
// WHY A ONE-CYCLE-LATE VERDICT IS ONLY EVER STALE IN THE CONSERVATIVE
// DIRECTION (the load-bearing argument). The set of WRITE_Q entries that alias
// a given queued read is FROZEN at the read's entry into the transport and
// only shrinks from there, so a verdict computed against the set at cycle N and
// applied at N+1 can wrongly HOLD a read (an aliasing write drained in between)
// but can never wrongly RELEASE one:
//
//   - An OLDER aliasing store is already visible when the read's first verdict
//     is computed. The cache consumes commands in order with producer-side
//     retry, so a store that precedes the read in program order reached the
//     write slot before the read reached the read slot, and it stays visible
//     from that cycle on — in the registered slot while the queue is full and
//     holding it, in WRITE_Q afterwards. Both are inside the comparison.
//   - A YOUNGER same-line store cannot join the set while the read is
//     outstanding. The read's MSHR is live from allocation until its drain
//     completes, so a store to that line hits the same-line comparator and
//     chains behind the fill as a store secondary (§5.3.1, §5.3.2's chain-merge
//     rule) rather than being written around into this queue. Nothing
//     same-line can appear in the write slot between the verdict and its use.
//
// COPY-ENGINE CARVE-OUT. Streaming-engine reads carry NO ordering guarantee
// against SIMT stores, by design and not by omission: an engine read has no
// MSHR, so the freeze argument above does not cover it, and the transport
// deliberately adds no hardware that would. The registered verdict may release
// an engine read past a same-line SIMT write that arrives in the write slot the
// same cycle. A store racing an in-flight async copy of the same region is a
// software race, bounded by the copy-completion primitive (§2.7.3), and §5.4
// lists the non-guarantee explicitly.
//
// THE SCREEN'S PLACEMENT. The timing model carries the same registered
// verdict and the same one-cycle warm-up per read head (§5.6.1; every read
// submission is +1 on both machines), but on the cache side of this boundary
// — `L1Cache`'s own read queue and screen flops, ahead of its request slot —
// where here it sits in the transport behind the queued read. The harness
// calibration absorbs that placement into the bus model's delay so the two
// metadata heads coincide cycle for cycle (`tb/mem_common/avalon_slave.h`).
//
// PROGRESS. A screened read always yields to a write, and the queue drains in
// FIFO order, so the matching entries reach the port and the read follows: the
// screen can delay a read, never wedge it. The verdict tracks the live set
// every cycle while a head waits, so a match that clears releases the read one
// cycle later. It cannot starve writes either — it is the only thing that ever
// lets a write past a waiting read.
//
// THE POP IS EARLY BY ONE BEAT, AND THE SCREEN STILL HOLDS. The head record
// leaves WRITE_Q when its LAST beat is loaded into the beat presenter, one
// beat before that beat is accepted on the bus, so for one window the write is
// in flight while invisible to the screen. No read can be presented in that
// window: the command register is not free until the last beat is ACCEPTED
// (`wr_done` below), and a read taken on that cycle reaches the wrapper the
// cycle after, strictly behind the write's final beat.
//
// ---------------------------------------------------------------------
// THE HEAD-HOLD BEAT SOURCE
//
// The wrapper does not capture the write payload. WRITE_Q's head is HELD while
// its burst plays and this module presents ONE BEAT at a time —
// `req_wdata_q` / `req_wbe_q`, `AVL_DATA_W` + `AVL_BE_W` wide — advancing on
// the wrapper's combinational-backward `wr_beat_taken`. That is what keeps a
// 1,024-bit payload from being registered twice (once here in the command
// register, once there in the burst engine); the price is that the head's slot
// stays occupied for the burst, so the queue holds one fewer record than a
// pop-at-handoff form would.
//
// THE HOLD IS NOW A POINTER, NOT A FLOP. The beat mux reads the ring's
// ASYNCHRONOUS output at the registered head pointer, so the record is
// available in the same cycle a `fifo_reg` head flop would have presented it
// and the presenter's cadence is untouched. What changes is the physical shape
// of the load path: `wq_head_q -> LUTRAM lookup -> beat mux -> presenter flop`
// is a register-to-register path with a memory element in it where the old one
// had only a mux, so it is a new leg for the P17 refit to price.
//
// The command register is FREE again — reloadable with the next read or write
// — on the cycle the burst's last beat is accepted, which is the same cycle a
// pop-at-handoff form would have freed the wrapper. Back-to-back bursts
// therefore keep the port's one-per-(LINE_BEATS+1)-cycle cadence.
//
// ---------------------------------------------------------------------
// THE METADATA / DATA SPLIT (the load-bearing structural decision)
//
// A read completion has two halves with completely different consumption
// shapes, and they travel on two channels:
//
//   1. METADATA {id, line_addr} is QUEUED (`fifo_reg`, depth MAX_READ_IDS) and
//      POPPED AT LEISURE. It is the sim's `current_has_response` /
//      `current_response_front` / `stage_response_pop` triple: the client reads
//      the show-ahead head, decides (the §5.3.4 id-range check — the L1 skips a
//      copy-range head, the engine pops it), and pops when it acts. A head the
//      client leaves alone stays put, including across the deferred-fill window
//      of §5.3.4. One entry per COMPLETED READ, pushed by the read's LAST beat.
//      20 entries x 37 bits is 740 flops.
//
//   2. LINE DATA is NOT QUEUED, AND NEVER EXISTS AT LINE WIDTH HERE. Each
//      AVL_DATA_W beat the wrapper presents is forwarded once, registered,
//      id- and index-tagged, the cycle after the wrapper produces it —
//      `fill_beat_valid_q` is a SINGLE-CYCLE PRESENTATION per BEAT (LINE_BEATS
//      of them per read, in ascending index order) and the beat is gone the
//      next cycle. Clients capture beats into the per-id storage they already
//      own (the L1's fill staging, §5.3.1; copy-engine line buffers, §4.6.2),
//      which is where the data has to end up regardless. Queueing whole lines
//      here would cost MAX_READ_IDS x 1,024 = 20,480 flops of pure duplication;
//      re-assembling one would cost a further 1,024 for a line that is
//      immediately taken apart again.
//
// The two halves meet on the READ'S LAST BEAT: the metadata push and the final
// beat's register load happen on the same edge, so a client whose queue was
// empty sees `rd_resp_valid_q` one cycle after that beat is presented, which is
// the same cycle its own last-beat receipt stands. They diverge only when the
// client leaves metadata queued — by which time it has captured every beat by
// id.
//
// Single presentation is safe at the source: the port returns at most one beat
// per cycle and the LINE_BEATS beats of one read arrive under one id (§5.6.1
// in-order returns), so a client sized to the id ceiling always has room.
//
// ---------------------------------------------------------------------
// BY-CONSTRUCTION LEGALITIES (unguarded, in the `fifo_reg` / mem_bus_wrapper
// tradition — a transport that silently drops is a transport whose bugs surface
// far from their cause)
//
//   - THE READ PATH NEVER STALLS. There is no backward wire on the read request
//     slot, matching the sim (`set_next_read_request` cannot fail, and §5.6's
//     reserved read region is what makes that true there). Here it is true
//     structurally: the internal read queue is MAX_READ_IDS deep, and §5.3.4
//     makes read ids UNIQUE while outstanding — [0, num_mshrs) is an MSHR
//     index, [num_mshrs, +copy_engine_max_inflight) a copy line-buffer index —
//     so at most MAX_READ_IDS reads exist at once. A live read occupies exactly
//     one slot of exactly one of {internal read queue, issued-address queue +
//     the wrapper's pending-id queue, response-metadata queue} at a time, so no
//     one of those three can be pushed while full. Read acceptance must stay
//     unconditional for the same reason it does in the sim: the L1 miss path
//     discards the acceptance result, so a refused read would leave an MSHR
//     allocated forever. THE SCREEN DOES NOT WEAKEN THIS: it delays a read's
//     SUBMISSION to the bus, never its ACCEPTANCE from the client.
//   - `rd_req_addr_q` / `wr_req_addr_q` are LINE_BYTES-aligned (low 7 bits
//     zero) — clients only produce line addresses (the wrapper restates this).
//   - `rd_resp_pop` while `!rd_resp_valid_q` is ILLEGAL (the `fifo_reg` pop
//     contract, carried through).
//   - THE WRITE RING NEVER READS THE SLOT IT IS WRITING (`prim_ram_mlab`'s
//     same-address input contract). The pointers satisfy
//     `tail - head == size (mod WR_DEPTH)` every cycle — they move on exactly
//     the events the counter does — so `tail == head` only at size 0 or size
//     WR_DEPTH. At WR_DEPTH the queue is FULL, `wr_req_stall` is asserted and
//     the push gate below refuses the write, so no write happens. At 0 the
//     queue is EMPTY, `wr_q_head_valid_q` is low, and nothing captures the
//     read: `take_wr` is false, so neither the beat presenter nor `req_addr_q`
//     loads. The wrapper leaves `rdata` undefined for that cycle and no
//     consumer looks. WR_DEPTH is a power of two (guarded at elaboration), so
//     the pointer wrap is a plain increment and the modular argument is exact.
//
// ---------------------------------------------------------------------
// QUEUE SIZING ARGUMENTS
//
//   - Internal read queue, DEPTH = MAX_READ_IDS (20). The id-uniqueness ceiling
//     above. Exact, not conservative.
//   - Issued-read-address queue, DEPTH = MAX_READ_IDS (20). Holds one entry per
//     read the wrapper has taken but not yet returned — a subset of the same
//     ceiling. This queue exists because the wrapper's response channel carries
//     {id, data} and NOT the address (deliberately: the wrapper is the protocol
//     layer and Avalon read returns carry no address), while §5.6's response
//     contract has the L1 pairing completions with line addresses. Returns are
//     strictly in issue order (§5.6.1: the MPFE restores per-port order), which
//     is the same property the wrapper's own pending-id queue rests on, so the
//     pairing is head-to-head with no tag matching.
//   - Response-metadata queue, DEPTH = MAX_READ_IDS (20). Same ceiling; this is
//     the sim's documented response-queue bound (§5.6, "Read response queue").
//   - Write queue, DEPTH = WRITE_Q_DEPTH (4). The restated `write_buffer_depth`
//     (§5.3.2) — this queue IS the write buffer. `wr_req_stall` is its
//     `full_q`, which is exactly the sim's `next_request_stall()`.
//
// ---------------------------------------------------------------------
// WRAPPER-FACE ARBITRATION: READS STRICTLY OVER WRITES, QUALIFIED BY THE SCREEN
//
// One request at a time crosses to `mem_bus_wrapper` (its engine is serialized
// — Avalon cannot post a read and a write concurrently on this port). When both
// queues have a head, the READ wins, unconditionally and without aging, UNLESS
// the screen holds it. This is the RTL form of the sim's reserved-read-region
// rule (§5.6, "Bounded request FIFO with reserved regions"): reads are never
// starved by writes, because a cache miss is latency-critical (a warp is
// blocked on it) while a write-through is fire-and-forget.
//
// A WARMING-UP READ HEAD IS NOT OVERTAKEN. The registered verdict leaves a read
// head ineligible for its first cycle, and a pending write does NOT take the
// port in that cycle: the arbiter starts a write only when there is no read
// head at all, or when the current head carries a VALID verdict saying MATCH.
// The alternative — letting a write in during the warm-up — would give a write
// the channel on the strength of a verdict that has not been computed, turning
// strict reads-first into "reads-first unless a write was ready first". The
// price is one idle port cycle when a read arrives with writes pending; the
// port is not a bottleneck the arbiter can fill anyway (a burst occupies it for
// LINE_BEATS+1 cycles), and reads-first is the property a blocked warp feels.
//
// ORDERING SAFETY OF THE REORDERING. A read that DOES overtake queued writes
// is, by the screen, a read of a DIFFERENT line, and cross-line order is not
// promised (§5.4's "Not guaranteed" entry). Same-line order is exactly what the
// screen and the port's own ordering rule close between them.
//
// The priority is evaluated over the QUEUE HEADS feeding a registered command
// hand-off, so it never recalls a decision already made: a write committed into
// the command register — like a burst already in progress on the bus — is not
// preempted by a read that arrives afterward.
//
// ---------------------------------------------------------------------
// AMBIGUITY 1, RESOLVED — `rd_slot_staged` is post-flop here, and that is NOT
// where a second client's yield is taken.
//
// The sim's `next_read_request_staged()` peeks at the PulseReg's `next_` half:
// the copy engine, evaluating later in the same sweep, sees the claim the cache
// staged THIS cycle and yields the slot before staging its own. In RTL the slot
// arrives already registered (REGISTERED forward is the tree's law), so the
// earliest THIS module can report a claim is the cycle the claim is presented —
// one cycle later than the sim's peek relative to the deciding client. This
// output therefore means "the read slot carries a claim THIS cycle", and it is
// NOT what a second client yields on.
//
// THE YIELD WIRE IS PRODUCED ONE BOUNDARY EARLIER, in `l1_cluster`, where the
// two clients are muxed onto these wires: `copy_rd_slot_staged` is the cache's
// COMBINATIONAL staging decision (`ms_alloc_valid && !ms_alloc_merge`), the
// very term the cache registers into `rd_req_valid_q`. A client that stages
// only on cycles it reads that term low therefore yields on exactly the
// information the sim's pre-flop peek carries, on the same cycle relative to
// the deciding client — the two forms are EQUIVALENT, not merely close, and
// there is no sim-vs-RTL divergence on this boundary (spec §5.3.4, §5.6). This
// output survives as the transport's own honest report of its slot, which is
// what `l1_cluster` re-exports for observation and what the equality
// `cache_rd_req_valid_q == $past(copy_rd_slot_staged)` is checked against.
//
// ---------------------------------------------------------------------
// THE TRANSPORT-IDLE OBSERVABLE (§5.6.1's other half)
//
// `transport_idle` reports that no external-memory transaction is held
// anywhere in this unit. Five structures can hold one, and each contributes
// its own term because none of them implies another:
//
//   1. The presenting client face — `rd_req_valid_q`, `wr_req_valid_q`. A
//      request standing at the face this cycle is not yet in any queue here
//      (the read push lands next edge, the write push lands next edge unless
//      the buffer is full), so without these terms the reduction would read
//      idle on the last cycle before the work arrives.
//   2. The read request queue — a read staged and not yet submitted.
//   3. The issued-read pairing queue — a read on the bus whose last beat has
//      not returned. This is also what covers every fill beat of a live line:
//      the queue pops on the LAST beat, so beats 0..LAST-1 and the cycle of
//      the last beat all sit under a non-zero occupancy.
//   4. The read-response metadata queue — a completed read the client has not
//      popped. It becomes non-empty on the same edge `fill_beat_valid_q`
//      presents the last beat, so the beat presentation needs no term of its
//      own: term 3 covers it up to that edge and term 4 from it.
//   5. The write buffer and the command register — `wr_q_size_q` for buffered
//      records, `req_valid_q` for a command committed to the wrapper face. The
//      two do not overlap at the tail: the head record pops at the PENULTIMATE
//      beat, so the last beat of a burst is held by `req_valid_q` alone.
//
// WHAT A POSTED WRITE LEAVES UNOBSERVABLE. Avalon-MM posts writes and the
// design synthesizes no write response (§5.6.1), so the last observable event
// in a write's life is the wrapper accepting its final beat. `transport_idle`
// therefore means "this SM has handed every write to the port and has no read
// outstanding", which is what the port's own ordering rule turns into
// visibility — it cannot mean "the bytes are in the DRAM array". A drain
// predicate built on it inherits that boundary.
module lsu_mem_if (
    input  logic                          clk,
    input  logic                          rst_n,

    // -----------------------------------------------------------------
    // SM client face — read requests
    // -----------------------------------------------------------------
    // REGISTERED forward (the client's flop outputs). No backward wire: read
    // acceptance is unconditional (see BY-CONSTRUCTION LEGALITIES).
    input  logic                          rd_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]    rd_req_addr_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]  rd_req_id_q,

    // COMBINATIONAL backward (producer = this module, consumer = the second
    // read client of §5.3.4; asserted = the slot is claimed = blocking).
    output logic                          rd_slot_staged,

    // -----------------------------------------------------------------
    // SM client face — write requests (the §5.3.2 masked store record)
    // -----------------------------------------------------------------
    // REGISTERED forward. A stalled client HOLDS the request; the queue takes
    // it on the first cycle `wr_req_stall` is clear (the `wr_en && !stall`
    // AND-gate the sim's drain path writes as a stall check before staging).
    input  logic                          wr_req_valid_q,
    input  logic [lsu_pkg::ADDR_W-1:0]    wr_req_addr_q,
    input  logic [lsu_pkg::LINE_W-1:0]    wr_req_data_q,
    // Per-byte write enables for `wr_req_data_q`. The record is the data
    // array's COMPOSE TAP, published whether or not the array write was
    // suppressed (§5.3.2's RTL note), so all three enqueue arms — store hit,
    // written-around store miss and store-secondary drain — carry exactly the
    // bytes their lanes named and no others. That is correct under
    // write-through for the resident arms too: every byte the mask omits
    // already equals memory.
    input  logic [lsu_pkg::LINE_BYTES-1:0] wr_req_be_q,

    // COMBINATIONAL backward (producer = this module, consumer = the write
    // client; asserted = blocking). This IS `WRITE_BUFFER_FULL`.
    output logic                          wr_req_stall,

    // -----------------------------------------------------------------
    // SM client face — read-response METADATA (queued, popped at leisure)
    // -----------------------------------------------------------------
    // REGISTERED forward, show-ahead head.
    output logic                          rd_resp_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  rd_resp_id_q,
    output logic [lsu_pkg::ADDR_W-1:0]    rd_resp_addr_q,

    // COMBINATIONAL backward (illegal while !rd_resp_valid_q).
    input  logic                          rd_resp_pop,

    // -----------------------------------------------------------------
    // SM client face — fill DATA BEATS (single presentation, guaranteed-accept)
    // -----------------------------------------------------------------
    // REGISTERED forward, one cycle per returned BEAT (LINE_BEATS per read, in
    // ascending index order under one id), no backward wire. The client MUST
    // capture on the presenting cycle.
    output logic                          fill_beat_valid_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  fill_beat_id_q,
    output logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] fill_beat_idx_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0] fill_beat_data_q,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — request out
    // -----------------------------------------------------------------
    // REGISTERED forward; held unchanged while `req_stall` (the wrapper's
    // hold-while-busy contract). On a write, `req_wdata_q` / `req_wbe_q` carry
    // ONE BEAT of the head record and advance on `wr_beat_taken`.
    output logic                          req_valid_q,
    output logic                          req_write_q,
    output logic [lsu_pkg::ADDR_W-1:0]    req_addr_q,
    output logic [lsu_pkg::MEM_ID_W-1:0]  req_id_q,
    output logic [lsu_pkg::AVL_DATA_W-1:0] req_wdata_q,
    output logic [lsu_pkg::AVL_BE_W-1:0]  req_wbe_q,

    // COMBINATIONAL backward (producer = the wrapper; asserted = blocking).
    input  logic                          req_stall,
    // COMBINATIONAL backward (producer = the wrapper; asserted = the presented
    // write beat was accepted on the bus this cycle).
    input  logic                          wr_beat_taken,

    // -----------------------------------------------------------------
    // mem_bus_wrapper face — completions in
    // -----------------------------------------------------------------
    // REGISTERED forward, guaranteed-accept (the wrapper's contract; the
    // queues below are sized to the architectural ceilings that make it safe).
    // One BEAT per presentation — see THE METADATA / DATA SPLIT.
    input  logic                          resp_beat_valid_q,
    input  logic [lsu_pkg::MEM_ID_W-1:0]  resp_id_q,
    input  logic [$clog2(lsu_pkg::LINE_BEATS)-1:0] resp_beat_idx_q,
    input  logic [lsu_pkg::AVL_DATA_W-1:0] resp_data_q,

    // -----------------------------------------------------------------
    // Status out
    // -----------------------------------------------------------------
    // TRANSPORT IDLE — the §5.6.1 kernel-completion condition's TRANSPORT
    // half, the half `lsu_l1`'s `st_idle_q` states it cannot see. Asserted
    // when no external-memory transaction is held anywhere in this unit: see
    // THE TRANSPORT-IDLE OBSERVABLE in the header for the term-by-term
    // argument and for what a posted write leaves unobservable.
    //
    // COMBINATIONAL, and deliberately so, matching `lsu_cluster`'s `st_idle`
    // (and carrying no `_q` suffix for the same reason): every term is a flop
    // output — this unit's own occupancies and command register, and the
    // client's two presenting valids — so registering the reduction would
    // publish the condition a cycle after it became true and give a consumer
    // that ANDs it with `st_idle` two different time bases.
    output logic                          transport_idle
);

    localparam int unsigned ADDR_W     = lsu_pkg::ADDR_W;
    localparam int unsigned ID_W       = lsu_pkg::MEM_ID_W;
    localparam int unsigned LINE_W     = lsu_pkg::LINE_W;
    localparam int unsigned LINE_BYTES = lsu_pkg::LINE_BYTES;
    localparam int unsigned MAX_READS  = lsu_pkg::MAX_READ_IDS;
    localparam int unsigned WR_DEPTH   = lsu_pkg::WRITE_Q_DEPTH;
    localparam int unsigned AVL_W      = lsu_pkg::AVL_DATA_W;
    localparam int unsigned AVL_BE_W   = lsu_pkg::AVL_BE_W;
    localparam int unsigned BEATS      = lsu_pkg::LINE_BEATS;

    // Line-address geometry: the low OFF_W bits of a line address are zero by
    // contract, so the screen and the queue carry only the line field.
    localparam int unsigned OFF_W  = $clog2(LINE_BYTES);
    localparam int unsigned LADR_W = ADDR_W - OFF_W;

    // Record widths. Address occupies the low field of the read record so a
    // head slice is a bare part-select; the write record is {enables, data},
    // sliced by beat on the way out (its address lives in `wq_line_q`).
    localparam int unsigned RD_REC_W = ADDR_W + ID_W;         // {id, addr}
    localparam int unsigned WR_REC_W = LINE_W + LINE_BYTES;   // {be, data}

    // Write-ring pointer geometry. WR_DEPTH is a power of two, so a pointer is
    // exactly $clog2(WR_DEPTH) bits and the wrap is a plain increment.
    localparam int unsigned WQ_PTR_W = $clog2(WR_DEPTH);
    localparam logic [WQ_PTR_W-1:0] WQ_PTR_ONE = {{(WQ_PTR_W-1){1'b0}}, 1'b1};

    // Occupancy-output widths, per fifo_reg's port list.
    localparam int unsigned RD_CNT_W = $clog2(MAX_READS + 1);
    localparam int unsigned WR_CNT_W = $clog2(WR_DEPTH + 1);

    // Beat indexing, in the mem_bus_wrapper idiom: apostrophe casts are outside
    // the frontend-intersection subset (rtl_coding_standard.md § The subset is
    // pinned empirically), so constants are part-selected.
    localparam int unsigned BEAT_W    = $clog2(BEATS);
    localparam int unsigned BEATS_M1  = BEATS - 1;
    localparam int unsigned BEATS_M2  = (BEATS >= 2) ? (BEATS - 2) : 0;
    localparam logic [BEAT_W-1:0] BEAT_ONE    = {{(BEAT_W-1){1'b0}}, 1'b1};
    localparam logic [BEAT_W-1:0] BEAT_LAST   = BEATS_M1[BEAT_W-1:0];
    localparam logic [BEAT_W-1:0] BEAT_PENULT = BEATS_M2[BEAT_W-1:0];

    localparam logic [WR_CNT_W-1:0] WR_CNT_ONE = {{(WR_CNT_W-1){1'b0}}, 1'b1};

    // Elaboration guard: the beat presenter's counter and the penultimate-beat
    // pop both assume a multi-beat line, which the §5.6.1 attach fixes at four.
    localparam int BAD_BEATS = (BEATS < 2) ? 1 : 0;
    // Elaboration guard: the write ring's pointers wrap by increment, which is
    // only the modulo the RDW argument needs at a power-of-two depth.
    localparam int BAD_WR_DEPTH = (((1 << WQ_PTR_W) != WR_DEPTH)
                                   || (WR_DEPTH < 2)) ? 1 : 0;
    generate
    if (BAD_BEATS != 0) begin : g_beats_guard
        lsu_mem_if_line_must_span_at_least_two_beats u_static_assert ();
    end
    if (BAD_WR_DEPTH != 0) begin : g_wr_depth_guard
        lsu_mem_if_write_queue_depth_must_be_a_power_of_two_of_at_least_two
            u_static_assert ();
    end
    endgenerate

    // -----------------------------------------------------------------
    // Internal read request queue (never full — see the header)
    // -----------------------------------------------------------------
    logic                 rd_q_head_valid_q;
    logic [RD_REC_W-1:0]  rd_q_head_q;
    logic                 rd_q_full_q;
    logic [RD_CNT_W-1:0]  rd_q_size_q;
    logic [RD_CNT_W:0]    rd_q_pushes_q;
    logic                 rd_q_pop;

    fifo_reg #(
        .WIDTH (RD_REC_W),
        .DEPTH (MAX_READS)
    ) u_rd_q (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (rd_req_valid_q),
        .push_data    ({rd_req_id_q, rd_req_addr_q}),
        .head_valid_q (rd_q_head_valid_q),
        .head_data_q  (rd_q_head_q),
        .full_q       (rd_q_full_q),
        .size_q       (rd_q_size_q),
        .pushes_q     (rd_q_pushes_q),
        .pop          (rd_q_pop),
        .stall        (1'b0)
    );

    logic [ADDR_W-1:0] rd_q_addr;
    logic [ID_W-1:0]   rd_q_id;
    assign rd_q_addr = rd_q_head_q[ADDR_W-1:0];
    assign rd_q_id   = rd_q_head_q[ADDR_W +: ID_W];

    assign rd_slot_staged = rd_req_valid_q;

    // -----------------------------------------------------------------
    // The write buffer: the record queue and its line-address field
    // -----------------------------------------------------------------
    logic                 wr_q_head_valid_q;
    logic                 wr_q_ctl_head_q;
    logic [WR_CNT_W-1:0]  wr_q_size_q;
    logic [WR_CNT_W:0]    wr_q_pushes_q;
    logic                 wr_q_push;
    logic                 wr_q_pop;

    // The literal `wr_en && !stall` gate: a request presented while the queue
    // is full is not taken, and the client holds it.
    assign wr_q_push = wr_req_valid_q && !wr_req_stall;

    // The queue's CONTROL half. This instance owns the occupancy and nothing
    // else: `wr_req_stall` IS its `full_q` (§5.3.2's WRITE_BUFFER_FULL),
    // `wr_q_size_q` is the screen's thermometer and the address field's
    // insertion index, and `wr_q_head_valid_q` is "a record is available".
    // The records themselves are in the LUTRAM ring below and the addresses in
    // `wq_line_q`, so the payload here is a placeholder: one bit, tied off,
    // because a FIFO's occupancy engine is what is wanted and duplicating it
    // locally would be a second thing to keep in sync with `fifo_reg`'s
    // contract (and would drop the bound `fifo_reg_sva` checker that watches
    // this queue's push/pop discipline).
    fifo_reg #(
        .WIDTH (1),
        .DEPTH (WR_DEPTH)
    ) u_wr_q (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (wr_q_push),
        .push_data    (1'b0),
        .head_valid_q (wr_q_head_valid_q),
        .head_data_q  (wr_q_ctl_head_q),
        .full_q       (wr_req_stall),
        .size_q       (wr_q_size_q),
        .pushes_q     (wr_q_pushes_q),
        .pop          (wr_q_pop),
        .stall        (1'b0)
    );

    // The record ring. One `prim_ram_mlab` slot per queue entry, written at the
    // tail on the push and read ASYNCHRONOUSLY at the head — so the head record
    // is available in the cycle the control half says a record is there, which
    // is what makes the storage swap schedule-free. Entries do not move: the
    // pointers travel instead of the payload, which is the whole saving over
    // the head-compacting shift this replaces.
    //
    // Same-address read-during-write is unreachable — `tail - head == size`
    // modulo WR_DEPTH, a full queue refuses the push and an empty queue's read
    // is not captured. The argument in full, including the power-of-two term,
    // is in BY-CONSTRUCTION LEGALITIES. Power-up needs no allowance either: a
    // slot is read only once the counter has admitted the push that wrote it.
    logic [WQ_PTR_W-1:0] wq_head_q;
    logic [WQ_PTR_W-1:0] wq_tail_q;
    logic [WR_REC_W-1:0] wq_rec;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wq_head_q <= '0;
            wq_tail_q <= '0;
        end else begin
            if (wr_q_push) begin
                wq_tail_q <= wq_tail_q + WQ_PTR_ONE;
            end
            if (wr_q_pop) begin
                wq_head_q <= wq_head_q + WQ_PTR_ONE;
            end
        end
    end

    prim_ram_mlab #(
        .WIDTH (WR_REC_W),
        .DEPTH (WR_DEPTH)
    ) u_wq_rec (
        .clk   (clk),
        .wen   (wr_q_push),
        .waddr (wq_tail_q),
        .wdata ({wr_req_be_q, wr_req_data_q}),
        .raddr (wq_head_q),
        .rdata (wq_rec)
    );

    // The address field of the same queue, head-compacted exactly as
    // `fifo_reg` compacts its entries and driven by the same push, pop and
    // insertion index — no second occupancy state exists (see the header).
    logic [LADR_W-1:0]   wq_line_q [WR_DEPTH];
    logic [WR_CNT_W-1:0] wq_ins_idx;
    logic [WR_DEPTH-1:0] wq_ins_oh;

    assign wq_ins_idx = wr_q_pop ? (wr_q_size_q - WR_CNT_ONE) : wr_q_size_q;
    assign wq_ins_oh  = wr_q_push
                      ? ({{(WR_DEPTH-1){1'b0}}, 1'b1} << wq_ins_idx)
                      : '0;

    // no-reset: wq_line_q[i] is consulted only at indices below wr_q_size_q
    // (reset inside the queue instance), and every slot is loaded in full by
    // the push that validates it.
    always_ff @(posedge clk) begin
        for (int unsigned i = 0; i < WR_DEPTH; i++) begin
            if (wq_ins_oh[i]) begin
                wq_line_q[i] <= wr_req_addr_q[ADDR_W-1 -: LADR_W];
            end else if (wr_q_pop && (i + 1 < WR_DEPTH)) begin
                wq_line_q[i] <= wq_line_q[i+1];
            end
        end
    end

    // Committed occupancy as a thermometer: entry i is live iff i < size. Taken
    // from the record queue's own `size_q` rather than a second valid vector,
    // so the two halves of one queue cannot disagree about how full it is.
    logic [WR_DEPTH-1:0] wq_vld;
    assign wq_vld = ~({WR_DEPTH{1'b1}} << wr_q_size_q);

    // -----------------------------------------------------------------
    // The read-ordering screen (§5.3.2), verdict registered
    // -----------------------------------------------------------------
    logic [LADR_W-1:0] rd_head_line;
    logic              rd_screen_match;
    logic              screen_valid_q;
    logic              screen_match_q;
    logic              rd_eligible;
    logic              rd_screened;

    assign rd_head_line = rd_q_addr[ADDR_W-1 -: LADR_W];

    always_comb begin
        // The registered write slot counts as buffered: the cache's enqueue and
        // the entry's appearance in the queue are one event architecturally.
        rd_screen_match = wr_req_valid_q
                          && (wr_req_addr_q[ADDR_W-1 -: LADR_W] == rd_head_line);
        for (int unsigned i = 0; i < WR_DEPTH; i++) begin
            if (wq_vld[i] && (wq_line_q[i] == rd_head_line)) begin
                rd_screen_match = 1'b1;
            end
        end
    end

    // The verdict register — the comparator bank's only consumer. `_valid`
    // tracks HEAD COHERENCE: it clears on the pop that retires the head the
    // verdict was computed for, and sets one cycle after a head is present, so
    // a verdict is never read against a head other than its own.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            screen_valid_q <= 1'b0;
            screen_match_q <= 1'b0;
        end else begin
            screen_valid_q <= rd_q_head_valid_q && !rd_q_pop;
            screen_match_q <= rd_screen_match;
        end
    end

    // Head validity falls only on a pop, and a pop clears the verdict, so
    // `screen_valid_q` already implies a live head: the two terms below are the
    // whole of "head valid AND its verdict is in" and cost no comparator.
    assign rd_eligible = screen_valid_q && !screen_match_q;
    assign rd_screened = screen_valid_q && screen_match_q;

    // -----------------------------------------------------------------
    // Wrapper-face arbitration and the head-hold beat presenter
    // -----------------------------------------------------------------
    // The command register is free to reload when it is empty, when a read has
    // been taken by the wrapper, or when a write burst's LAST beat has been
    // accepted — the write is only finished with the register then, because the
    // burst is sourced from it beat by beat.
    logic req_free;
    logic take_rd;
    logic take_wr;
    logic cmd_taken;
    logic wr_done;

    logic [BEAT_W-1:0] wbeat_q;
    logic [BEAT_W-1:0] wbeat_next;

    assign wr_done   = wr_beat_taken && (wbeat_q == BEAT_LAST);
    assign req_free  = !req_valid_q || (req_write_q ? wr_done : !req_stall);
    assign take_rd   = req_free && rd_eligible;
    // A write goes only when no read head is present at all, or when the head
    // present carries a verdict that says MATCH. A head still warming up keeps
    // the port idle rather than surrendering it (see the header).
    assign take_wr   = req_free && wr_q_head_valid_q
                       && (!rd_q_head_valid_q || rd_screened);
    assign cmd_taken = req_valid_q && !req_stall;

    assign rd_q_pop = take_rd;
    // The head is held until its last beat has been LOADED into the presenter;
    // popping then is what lets the next record be taken on the cycle that beat
    // is accepted, so a stream of writes keeps the port's burst cadence.
    assign wr_q_pop = wr_beat_taken && (wbeat_q == BEAT_PENULT);

    assign wbeat_next = (wbeat_q == BEAT_LAST) ? '0 : (wbeat_q + BEAT_ONE);

    // The beat slices of the head record. Beat b is data word b and its 32
    // enables; the record is {be, data}, so both are constant-strided and the
    // selects are the same variable part-select shape the burst engine used to
    // carry (rtl/core/mem_bus_wrapper.sv's beat mux, moved here with the data).
    // The record they slice is the ring's asynchronous output at the head
    // pointer, which stands in the cycle a head flop would have.
    logic [AVL_W-1:0]    wq_first_data;
    logic [AVL_BE_W-1:0] wq_first_be;
    logic [AVL_W-1:0]    wq_next_data;
    logic [AVL_BE_W-1:0] wq_next_be;

    assign wq_first_data = wq_rec[0 +: AVL_W];
    assign wq_first_be   = wq_rec[LINE_W +: AVL_BE_W];
    assign wq_next_data  = wq_rec[wbeat_next*AVL_W +: AVL_W];
    assign wq_next_be    = wq_rec[LINE_W + wbeat_next*AVL_BE_W +: AVL_BE_W];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            req_valid_q <= 1'b0;
            req_write_q <= 1'b0;
            wbeat_q     <= '0;
        end else if (take_rd) begin
            req_valid_q <= 1'b1;
            req_write_q <= 1'b0;
        end else if (take_wr) begin
            req_valid_q <= 1'b1;
            req_write_q <= 1'b1;
            wbeat_q     <= '0;
        end else begin
            if (req_free) begin
                req_valid_q <= 1'b0;
            end
            if (wr_beat_taken) begin
                wbeat_q <= wbeat_next;
            end
        end
    end

    // no-reset: req_addr_q / req_id_q are only consumed while req_valid_q
    // (reset) is set, and each is written by the same take that sets it. The
    // read arm leaves req_id_q's write to itself and the write arm leaves it
    // alone — the wrapper ignores the unused field for that direction.
    always_ff @(posedge clk) begin
        if (take_rd) begin
            req_addr_q <= rd_q_addr;
            req_id_q   <= rd_q_id;
        end else if (take_wr) begin
            req_addr_q <= {wq_line_q[0], {OFF_W{1'b0}}};
        end
    end

    // no-reset: the beat presenter is only consumed while req_valid_q (reset)
    // and req_write_q say a burst is live, and a take loads beat 0 in full.
    //
    // NOTE on the presenter's load cone: `take_wr` is both the load enable
    // and the first/next select for all 288 presenter flops. Its cone is
    // register-to-register — the read screen's comparator bank terminates one
    // rank earlier, at the verdict register — which is why the rank is kept
    // in its simplest form: fan-out banding of this enable and `EN_REPL` on
    // the read queue were both fitted against the unregistered screen and
    // measured INEFFECTIVE (same family, no slack progress), so the cut, not
    // the knob, is the remedy this cone carries. The DATA cone into the same
    // flops now runs through the ring's asynchronous lookup
    // (`wq_head_q` -> LUTRAM -> beat mux -> here) rather than through a head
    // flop and a mux; it is still register-to-register, one memory element
    // deeper, and P17 is what prices it.
    always_ff @(posedge clk) begin
        if (take_wr) begin
            req_wdata_q <= wq_first_data;
            req_wbe_q   <= wq_first_be;
        end else if (wr_beat_taken) begin
            req_wdata_q <= wq_next_data;
            req_wbe_q   <= wq_next_be;
        end
    end

    // -----------------------------------------------------------------
    // Issued-read-address pairing queue (in-order, per §5.6.1)
    // -----------------------------------------------------------------
    // A read is retired from the pairing queue by its LAST returning beat —
    // the beat that completes it — which is the same beat that pushes its
    // metadata. Earlier beats of the same read leave the head in place.
    logic                resp_line_done;

    assign resp_line_done = resp_beat_valid_q && (resp_beat_idx_q == BEAT_LAST);

    logic                rd_iss_head_valid_q;
    logic [ADDR_W-1:0]   rd_iss_head_q;
    logic                rd_iss_full_q;
    logic [RD_CNT_W-1:0] rd_iss_size_q;
    logic [RD_CNT_W:0]   rd_iss_pushes_q;

    fifo_reg #(
        .WIDTH (ADDR_W),
        .DEPTH (MAX_READS)
    ) u_rd_issued (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (cmd_taken && !req_write_q),
        .push_data    (req_addr_q),
        .head_valid_q (rd_iss_head_valid_q),
        .head_data_q  (rd_iss_head_q),
        .full_q       (rd_iss_full_q),
        .size_q       (rd_iss_size_q),
        .pushes_q     (rd_iss_pushes_q),
        .pop          (resp_line_done),
        .stall        (1'b0)
    );

    // -----------------------------------------------------------------
    // Read-response metadata queue + the single-presentation data forward
    // -----------------------------------------------------------------
    logic                rd_meta_full_q;
    logic [RD_CNT_W-1:0] rd_meta_size_q;
    logic [RD_CNT_W:0]   rd_meta_pushes_q;
    logic [RD_REC_W-1:0] rd_meta_head_q;

    fifo_reg #(
        .WIDTH (RD_REC_W),
        .DEPTH (MAX_READS)
    ) u_rd_meta (
        .clk          (clk),
        .rst_n        (rst_n),
        .push         (resp_line_done),
        .push_data    ({resp_id_q, rd_iss_head_q}),
        .head_valid_q (rd_resp_valid_q),
        .head_data_q  (rd_meta_head_q),
        .full_q       (rd_meta_full_q),
        .size_q       (rd_meta_size_q),
        .pushes_q     (rd_meta_pushes_q),
        .pop          (rd_resp_pop),
        .stall        (1'b0)
    );

    assign rd_resp_addr_q = rd_meta_head_q[ADDR_W-1:0];
    assign rd_resp_id_q   = rd_meta_head_q[ADDR_W +: ID_W];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            fill_beat_valid_q <= 1'b0;
        end else begin
            fill_beat_valid_q <= resp_beat_valid_q;
        end
    end

    // no-reset: the beat payload is only consumed when fill_beat_valid_q
    // (reset) is set, and every presented beat loads it in full.
    always_ff @(posedge clk) begin
        if (resp_beat_valid_q) begin
            fill_beat_data_q <= resp_data_q;
            fill_beat_id_q   <= resp_id_q;
            fill_beat_idx_q  <= resp_beat_idx_q;
        end
    end

    // -----------------------------------------------------------------
    // Transport idle (§5.6.1) — see THE TRANSPORT-IDLE OBSERVABLE
    // -----------------------------------------------------------------
    assign transport_idle = !rd_req_valid_q
                            && !wr_req_valid_q
                            && (rd_q_size_q    == '0)
                            && (rd_iss_size_q  == '0)
                            && (rd_meta_size_q == '0)
                            && (wr_q_size_q    == '0)
                            && !req_valid_q;

    // -----------------------------------------------------------------
    // Occupancy outputs this transport does not read
    // -----------------------------------------------------------------
    // Every queue but the write queue (whose full_q IS wr_req_stall, and whose
    // size_q the screen's thermometer reads) is bounded by construction, so its
    // FULL and PUSH-TOTAL outputs steer nothing — the occupancies themselves
    // are read by the idle reduction above. They are sunk here rather than left
    // dangling so the lint gate keeps its teeth everywhere else — the same
    // idiom mem_bus_wrapper uses.
    // The write address's low OFF_W bits join them: a line address has them
    // zero by contract, so the queue carries only the line field. So does the
    // write queue's placeholder head payload — its control half is instantiated
    // for the occupancy, and the records are in the ring.
    logic unused_occupancy_sink;
    assign unused_occupancy_sink =
          rd_q_full_q     && (|rd_q_pushes_q)
       && rd_iss_full_q   && (|rd_iss_pushes_q)
       && rd_iss_head_valid_q
       && rd_meta_full_q  && (|rd_meta_pushes_q)
       && (|wr_q_pushes_q) && wr_q_ctl_head_q
       && (|wr_req_addr_q[OFF_W-1:0]);

endmodule
