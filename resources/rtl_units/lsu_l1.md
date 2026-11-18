# lsu_l1 — the L1 data cache controller

Source: `rtl/core/lsu_l1.sv`. Sim mirror: `L1Cache` (`sim/src/timing/cache.cpp`,
`sim/include/gpu_sim/timing/cache.h`). Spec: §5.2.1, §5.3, §5.3.1–§5.3.4, §5.4, §5.6.1.

Symbols: C is the cycle the client slot is presented and accepted; B is the cycle the idle fill
FSM first sees a fetched line's beat 0 at the skid head (with the line's beats back to back on
the bus, which the fill rows assume, the cycle its last beat is accepted there); G is an
operation's array grant; N is its phased beat count at the lane<->line port (§5.3: N = SUM_p
max(1, quarters phase p touches), in [4, 16]), exact per operation; a fill walks the identity
presence pattern, so an install runs exactly BEATS = 4 beats.

## Contract

**Client face (§5.3.3).** The cache is a memoryless command consumer. The command fields are
`lsu_coalescer`'s flop outputs, held unchanged while `cmd_stall` is high; this module keeps no
copy and reads the wide fields (byte offsets, lane mask) straight from the slot when it needs
them — the tag lookup at C, the MSHR's allocate, the array command rank's load. `cmd_valid_q`
falls the cycle after acceptance: `busy_q` clears on the edge that raises `cmd_done_q`, so a
valid held into the outcome cycle would be re-accepted. Every post-acceptance read takes the
fields, never valid.

The outcome is a REGISTERED forward pulse, `cmd_done_q` / `cmd_retry_q` / `cmd_reason_q`. A
retry means the producer re-presents the same command, and it has exactly two causes, both of
which need a fresh tag verdict:

- **LINE_PINNED** — the miss would install into a set holding a pinned other line (§5.3.1). It
  gates a load miss (primary or secondary) and a chaining store miss; a written-around store
  miss reaches neither this gate nor MSHR_FULL.
- **TAG_STALE** — a fill installed into the command's set while the attempt was in flight
  (`stale_q`), or a chaining disposition outlived its chain (`act_chain_gone`).

PORT_BUSY, MSHR_FULL and WRITE_BUFFER_FULL are resources re-tested every cycle against the
verdict already held, so the attempt waits in place; the producer cannot tell a wait from a
bounce, and a bounce would cost a fresh lookup. `st_stall_q` publishes which resource is being
waited on. Producer obligations (unguarded): `cmd_line_addr_q` is a line address, and every
active lane's byte offset addresses a naturally aligned access of `cmd_size_q` inside that line
(§5.1); valid is low during reset; a command is re-presented after a retry and retired
otherwise; `cmd_wbeat_q` carries beat 0 until `cmd_dtake`, then beat p during dtake+p for the
BEATS cycles after it, held past the outcome pulse at dtake+1 (the walk ends two cycles after
it), and a bounced attempt (no dtake) leaves beat 0 standing.

**Payload.** Store words never cross the array command rank. They travel as a beat bus,
BEAT_LANES words per cycle, because every consumer takes them in that unit: the array's select
stage reads one phase group per beat in ascending order (§5.3's normative walk), and the MSHR's
payload columns are written and read per beat. A store hit or write-around takes its beats at
its grant (beat p during G+p, one cycle ahead of the select stage); a chained store secondary
registers its four beats onto the MSHR's payload write face over the four cycles after its
allocate; a store-secondary drain replays them out of those columns on the same grant-relative
schedule. `ms_pay_rd_data` is l1_mshr's asynchronous LUTRAM read of the addressed column.

**Sibling faces.** Every sub-unit input this module drives is one of its own flops, a sibling's
`*_q` output, or a slice of the client slot — except `ar_payload_beat_q`, which steers
`ms_pay_rd_data` — with only valid qualification and priority selection in between. No
presented value depends on a sibling output derived from it: `ms_alloc_valid` reads
`ms_alloc_full` (valid vector alone) and `ms_alloc_merge` (presented line against valid
entries), neither of which reads it. `ar_cmd_stall` drives the rank's load enable and the
grant's control pulses; the value a load writes never depends on it.

**Status and invalidation.** `st_idle_q` is the cache-side half of §5.6.1's completion idle (no
attempt, no MSHR active, no fill staged, no drain pending, no record held); the transport half
is `lsu_mem_if`'s `transport_idle`, carried separately up to `sm_top`. A consumer wanting the
whole condition ANDs them. L1 validity is cleared by `l1_tag_array` (reset and `flash_inv`,
§5.3, §4.9.1, §6.8); this controller has no invalidate port.

## Schedule

Constants named here are `cache.h`'s; the controller runs the same schedule.

| Flow | Cycles |
|---|---|
| Lookup | tag and pin queries at C; verdict C+2 (`tg_lu_*`, `pin_lu_*`, `ms_alloc_merge` together); disposition registered, act stands C+3 (`L1_ACT_LATENCY_CYCLES`) |
| Load hit | rank load C+3, grant C+4 (`L1_CLIENT_GRANT_LATENCY_CYCLES`), lanes at G+N+3 = C+N+7 (`L1_ARRAY_RESULT_TRAIL_CYCLES`) |
| Load miss (primary) | allocate C+3, read request C+4. Fill: F_IDLE sees the line's first beat and reads the entry; F_DESC B+1 captures set and tag; F_PIN from B+2 queries the pin file every cycle, verdict from B+4 (`L1_FILL_ARBITRATION_CYCLES`), ANDed with the receipt `ms_fill_ready_q` (set at B+3); rank load B+4, grant B+5, pin set B+6; array writes B+8..B+11; install complete and tag install B+12; primary GATHER rank-loaded B+12, granted B+13 (`L1_REPLAY_RANK_CYCLES`), lanes B+N+16 |
| Load secondary | allocate C+3; drained at its chain turn, granted its predecessor's N cycles after the predecessor's grant; lanes G+N+3. Identical whether the lookup missed or found the line resident over a live chain |
| Store hit / write-around | rank load C+3, grant C+4, array updated by G+N+2, taps G+4..G+N+3, record staged G+N+4 (`L1_STORE_RECORD_TRAIL_CYCLES`), or G+N+5 at the earliest through the shadow slot; a write-around suppresses the array write and the tap is its whole effect |
| Store secondary | allocate C+3, payload columns written C+4..C+7; drained as a SCATTER, payload replayed G..G+3, record staged G+N+4 (G+N+5 at the earliest via the shadow), entry released G+1 (`L1_MSHR_RELEASE_LAG_CYCLES`) |

Rates: one port-consuming client command per max(6, N) cycles — outcome at G+1, re-presentation
at G+2 (`L1_CLIENT_PORT_CADENCE_TRAIL_CYCLES`), and the port's N-cycle regrant; one
allocate-only command per 5 (`L1_CLIENT_ALLOC_CADENCE_CYCLES`); stores at the same max(6, N);
one chain member per its own N cycles. A record slot recurs every N+6 cycles, rank load to rank
load (freed by the transport's accept at G+N+4), so with the transport accepting at once two
slots sustain one record per (N+6)/2 cycles on average: a chain of store secondaries drains one
per 5 cycles at N = 4 and one per 5.5 at N = 5. The rank adds a cycle of latency to a drain,
not of period. A command racing an install retries one cycle later on both machines.

## Invariants

1. **One client command in flight.** `cmd_stall = busy_q || tg_cmd_stall`. The attempt retires
   at its array grant (`attempt_retire = grant_hit || ms_alloc_valid`), not at the rank's load.
   Checked in part: `rtl/tb/lsu_l1` PORT_BUSY case.
2. **Residency is not the hit condition (§5.4 *Guaranteed*).** Served directly only if the tag
   hits and `ms_alloc_merge` is low. Between the install (tag flips at B+12) and the last
   member's drain the line is resident while the chain is live; serving on residency would let
   a younger access overtake an older secondary. A resident access over a live chain allocates
   a secondary on that chain; it installs no tag, so it skips the pin gate (the pinned line is
   its own). Unchecked.
3. **MSHR pressure cannot wedge.** A same-line run consumes one entry each; the
   (NUM_MSHRS+1)-th access waits on MSHR_FULL holding no entry, rank slot or record slot, and
   the chain's drains need only the pinned line and the port. Checked in part (`rtl/tb/lsu_l1`
   MSHR_FULL, distinct lines).
4. **No cycle of an install's window is uncovered.** `l1_tag_array`'s `cmd_stall` refuses a
   command to the installing set presented on the install cycle; the same-row fill interlock
   keeps a hit out of the rank while an install into its row is pending (the array's turnaround
   would otherwise release it on the install's completion cycle, one cycle before `stale_q`
   could bounce it); `stale_q` bounces an attempt still resolving. The three are contiguous.
   Checked in part (`rtl/tb/lsu_l1` TAG_STALE, install-cycle refusal); interlock unchecked.
5. **A rank-held hit is never bounced.** The interlock refused its load while an install to its
   row was pending, and a later fill for that row cannot be granted while the rank holds the
   port; a disposition with `act_merge_q` never asks for the port. So no rank-abort path
   exists. Unchecked.
6. **The live `ms_alloc_merge` only falls under a held disposition.** `act_merge_q` keeps the
   verdict cycle's answer; only one client command is in flight, so no same-line allocate can
   raise the live one. For a miss the fall needs the chain's last drain, which follows the
   install that sets `stale_q` first; for a resident chaining disposition it is reachable, so
   the act bounces on `act_chain_gone` rather than allocate a store primary (§5.3.1: chain
   primaries are loads). Unchecked.
7. **The rank is never re-decided.** Arbitration runs only when the rank is free (empty or
   being granted); a loaded presentation rides to its grant, and the fill FSM advances on the
   load. Checked in part: `rtl/tb/lsu_l1` rank-arbitration and PORT_BUSY cases.
8. **The drain candidate is blocked for three cycles after the rank takes it** (rank holds it;
   release presented G+1; candidate lags to G+2), else an entry drains twice. Checked in part:
   `rtl/tb/lsu_l1` three-member chain case.
9. **The drain screen cannot fail and is not re-applied.** `l1_mshr.md` (Invariants, 2) argues
   it: a secondary heads its chain only after its predecessor's drain, and the chain pin has
   held the line resident since the install. Unchecked.
10. **Release at grant+1 is safe for both drain kinds.** A GATHER reads the array at its grant.
    A store drain's payload replay (G..G+3) outlives the release but cannot collide with a
    reallocation: the plane is column-banked per entry, the replay reads column t-G at cycle t,
    and an allocate at cycle A writes column t-A-1, so a collision needs A = G-1 — an allocate
    into an entry still valid at its drain's grant, which the file never offers. Checked in
    part (`rtl/tb/lsu_l1` chain case, no reallocation).
11. **Pin set and clear never coincide.** Set off a FILL grant, clear off a DRAIN grant, one
    grant per cycle; `l1_pin_file`'s same-set contract holds structurally. Unchecked.
12. **A chain's pin is not cleared under a live member.** `ar_last_q` reflects file state from
    before the rank's load, so allocates at and just before the load are invisible to it. A
    merging allocate links onto the tail, which for a last-member drain is the entry being
    released, so growth is the index equality `ms_alloc_tail_idx == ar_rel_idx_q`, tested for
    the allocate now, one and two cycles ago, held in `ar_grew_q` while the rank waits, and
    live on the grant cycle. At G+1 the release is presented but the file's valid bit has not
    fallen, so the allocate is held while `pin_clr_valid_q` stands. A suppressed clear never
    leaks: the new tail clears the pin at its own drain. Unchecked.
13. **At most two records reserved; every tap run finds a free slot.** A reservation counts
    against `wthru_free` from the cycle after its rank load until the transport accepts the
    record. A run's own reservation took the count to at most two at its load, so at its first
    tap at most one other record exists. The only state with the shadow full and the head clear
    lasts the one cycle before the hand-off, and a first tap on that cycle rides the hand-off.
    Checked in part: `rtl/tb/lsu_l1` WRITE_BUFFER_FULL case.
14. **Records reach the transport in SCATTER-grant order.** A run takes the head only when the
    head is clear and the shadow empty; the only other path into the head is the hand-off,
    which waits for the head to drain. Same-line stores reach memory in grant order (§5.4), and
    ledger entry 0 is the head's record whenever the head is valid. Unchecked.
15. **Tap runs are disjoint.** Two SCATTER grants are at least N apart and a run's taps are
    G+4..G+N+3, so one accumulation is live at a time and the run control (`tap_run_q`,
    `acc_shadow_q`, `wthru_addr_q`) is singular. This also makes §5.3.2's single enqueue port
    need no arbitration. Unchecked.
16. **The read hold covers exactly the blind window (§5.4).** The transport's §5.3.2 screen
    sees a record only once the head publishes it. A same-line miss allocate — where the
    external read is issued — waits while any record still inside this module names its line:
    ledger entry 1, entry 0 until the head is valid, and the pending reservation (its line in
    `ar_line_q`). A read released on the head-valid cycle reaches the transport's read queue
    after the record stands in the slot and is screened there. Records drain without the
    client, so the hold always clears. Unchecked.

## Why this shape

- **The array command rank.** Without it the client slot feeds the MSHR's same-line
  comparators, this module's arbitration and row steering, and the array's grant and
  operand-record enable in one period. The rank terminates the arbitration and operand mux in
  flops; the array sees a registered command, as its contract asks. It costs one cycle of
  latency (in the schedule above) and no period.
- **Priority resolves at the rank's load, on flop-only terms.** FILL > PDRAIN > SDRAIN > HIT
  (§5.3.1); the primary's replay heads the drain tier because nothing else on its chain can
  proceed before it. Moving the decision a cycle earlier does not weaken the priority: the rank
  is a one-deep in-order staging of the chosen operation, and a fill that becomes ready behind
  a held hit waits at most that hit's remaining refusal.
- **The store fork is registered** (`act_merge_q`), lifting the MSHR's comparator bank out of
  the rank's load cone.
- **Pin set off the install grant (G+1), not its completion.** The pin protects the only copy
  of fetched data until the primary's drain reads it (§5.3.1). The FSM installs one line at a
  time, so no competing fill is requested before this one's drain is granted, and the pin is
  committed well before that.
- **Release one cycle after the drain's grant**, not after its beat run, gives one member per
  its own N cycles; releasing at completion would add N+1 per member (unchecked).
- **Two write-record slots.** With one, a record's occupancy would set the store's period at
  N+6 against every other command's 6. The head slot is the transport's registered write slot,
  so a run that finds the face clear is staged at G+N+4 with nothing in between; the shadow is
  handed over by a load enable, never a multiplexer, so the write face stays REGISTERED
  forward. WRITE_BUFFER_FULL is the record gate `!wthru_free`, a flop occupancy that never
  reads the transport's `wr_req_stall`.
- **Reservation at the rank's load,** the cycle `wthru_free` is tested; at the grant a third
  SCATTER could enter the freed rank. The ledger push lands one edge later from `ar_line_q`
  (`wrec_pend_q` stands for the first cycle) so the ledger's write is flop-to-flop rather than
  from the arbitration mux.
- **The read hold holds the allocate,** not a queued read: inside the cache the read has no
  existence apart from the allocate that issues it.
- **The record merge replaces under byte enables** rather than ORing, so the record agrees with
  the line the array wrote even for a §5.2 same-byte collision whose value is undefined (§5.3.2
  requires the two views agree).
