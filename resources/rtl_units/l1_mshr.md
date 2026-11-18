# l1_mshr

The L1 data cache's MSHR file (`rtl/core/l1_mshr.sv`). Spec: §5.3, §5.3.1,
§5.3.4, §5.6.1. Sim mirror: `MSHRFile` (`sim/src/timing/mshr.cpp`), with the
allocate in `L1Cache::commit_miss_alloc`, the release in
`L1Cache::retire_pending_release` and the chain-head scan in
`L1Cache::drain_chain_head` (`sim/src/timing/cache.cpp`).

## Contract

The unit answers two questions, "which MSHR does this miss join or take?" and
"which chain entry drains next?", and owns one piece of state, the entry. It
has no data plane: the fill beats are staged in `l1_fill_skid`, the line is
installed into `l1_data_array`, and the chain pin is `l1_pin_file`'s.

**The entry.** §5.3.1's `valid`, `cache_line_addr`, `is_store`,
`next_in_chain` and `is_secondary` are interpreted here: they decide
allocation, merging, chain order and drain eligibility. Everything else is
request metadata, stored and returned untouched and never decoded, in two
kinds:

- **The control column**, `META_CTL_W` bits, written whole at the allocate
  and read whole by the entry-read port and the drain candidate. Its layout
  is the controller's (`lsu_l1`); `l1_cluster` sizes it.
- **The payload columns**, `PAY_COLS` of `PAY_BEAT_W` bits: the per-lane
  store words, one beat group per column. They are written one column per
  cycle after a store secondary's allocate, at `alloc_idx_q`, and read one
  column per cycle by the replay of that entry's drain. A load allocation
  never writes them; its drain is a gather and the payload is don't-care.

`next_in_chain` is held as {`next_valid_q`, one-hot `next_oh_q`} (§5.3.1's
*Simulator note*), so both chain scans are pure bitwise.

**Interrogation outputs.** `alloc_full` (§5.3.1's `MSHR_FULL`) is the
committed valid vector's AND. `alloc_merge` is the same-line scan: a valid
entry with no successor whose line matches. `alloc_tail_idx` names that
tail. None depends on `alloc_valid_q`, so the controller can ask about a
miss it has not committed. `alloc_full` is combinational so that `MSHR_FULL`
costs one cycle, not a registered round trip. `alloc_merge` exists for §5.3's
store-miss fork: a store miss chains only if a same-line fill is in flight
and otherwise writes around, and it must know before committing, because a
store that allocated a primary would issue an external read nothing can
recall.

**The read request slot.** A primary's fetch is issued here because its id
is the index just picked (§5.3.4); routing the index through the controller
would add a cycle to the miss-to-fetch path. The sim publishes the primary's
read one cycle behind the allocate the same way (unchecked). The slot has no backward
wire: `lsu_mem_if`'s read acceptance is unconditional.

**The fill receipt.** The transport presents each line as LINE_BEATS beats
under one id in ascending order (§5.6.1). Only the id and index are read:
the last beat of an id in [0, NUM_MSHRS) sets `fill_ready_q[id]`, the cycle
the whole line is staged and the entry becomes installable. Ids at or above
NUM_MSHRS are copy-engine line buffers (§5.3.4); the test is a zero-compare
on the id bits above the index, which is why NUM_MSHRS is a power of two.

## Schedule

N is the cycle a command stands on the controller's flops.

| Event | Cycle |
|---|---|
| allocate presented; pick, scan and link resolve on the file at the start of N | N |
| entry in the file; `alloc_*_q`; a primary's `rd_req_*_q` | N+1 |
| release presented | N |
| slot free (not reusable at N) | N+1 |
| entry read presented | N |
| `erd_*_q` record | N+1 |
| last fill beat presented | N |
| `fill_ready_q` set, until release | N+1 |
| secondary becomes its chain's head in the file | N |
| `drain_*_q` offers it | N+1 |

Because the pick reads committed state, a full file that releases an entry at
N still reports full at N: the extra `MSHR_FULL` cycle §5.3.1 names. Every
entry, primary and secondary, is released at its own drain (§5.3.1); the
controller presents the release `L1_MSHR_RELEASE_LAG_CYCLES` (one) after the
drain's grant. By then the record is consumed: the controller's rank captured
the control column at the drain's load and the array latches it at the grant.
The payload replay outlives the release (invariant 5).

## Invariants

1. **One tail per chain, and links stay within a line.** A merging allocate
   links onto the matching entry with no successor and takes a free slot, so
   the old tail gains a successor as the new entry becomes the tail. The scan
   still isolates the lowest match to stay deterministic. Hence "the tail
   matches" equals "some valid entry holds this line", and the head test needs
   no line-address compare. Checked by `rtl/tb/l1_mshr` (merge and chain
   cases).
2. **The head is derived.** A secondary heads its chain exactly when no valid
   entry points at it, the sim's own scan; a stored head pointer would be
   state the sim does not have. One candidate is published, the lowest-index
   head. The sim also screens a candidate on the tag array (resident, matching
   tag, pinned); for a chain head that screen does not fail, because the head
   becomes head only when its predecessor is released after a drain that ran
   on the resident line, and the chain pin is set by every install and cleared
   no earlier than the last member's drain (§5.3.1). The controller does not
   re-apply the screen: `lsu_l1`'s `sdrain_ok` tests only its double-drain
   suppression. The derivation and the lowest-index pick are checked by the
   testbench's chain-promotion and two-chain cases; the screen argument is
   unchecked.
3. **The two control banks are identical.** Both take the same allocate
   write, so neither is authoritative. This holds only because both
   instances name the same three write signals; unchecked.
4. **No captured control-bank read collides with a write.** The only write is
   an allocate into the free slot (`free_oh` isolates `~valid_q`). The
   entry-read rank captures only under `erd_req_valid_q`, whose index is a
   live entry by contract, and the candidate rank only under `drain_hit`,
   whose index comes from `sec_head`, a subset of `valid_q`. Valid and free
   are disjoint. On an uncaptured cycle the read address may name the row
   being written; `rdata` is then undefined and unused, which
   `prim_ram_mlab`'s contract allows. The write enable is the per-entry
   `take` with the decode factored out, so this does not rest on the
   `alloc_full` contract. Unchecked.
5. **Payload columns are read after they are written, never at a write.** A
   burst for an allocate at A writes column k at the edge ending A+1+k; a
   replay granted at G reads column k during G+k. The candidate lags the file
   by a cycle, so an entry allocated at A is offered no earlier than A+2 and
   G >= A+2: each column is read after its write. When the replayed entry is
   released (presented at G+1) and reallocated, the new allocate is at G+2 or
   later and writes column k no earlier than G+3+k, after the replay read it.
   §5.3's controller note states the same offset. The payload read address is
   the index the controller's array command rank captured at the drain's
   load, not the candidate's, because the candidate can move to another
   chain the moment another entry releases. Outside a replay the parked
   address may name a released or reallocated entry; that read is uncaptured,
   which `prim_ram_mlab` allows. Checked in part by the testbench's payload
   cases.
6. **The receipt is unconditional and sticky.** Nothing the controller does
   can delay or refuse it, and it stands until release however long the
   install is deferred; §5.3.4's deferred-fill window and deadlock-freedom
   argument depend on that. Checked by the testbench's receipt cases.

**Power-up.** `prim_ram_mlab` models an all-zero array but forbids relying
on it. No reader needs it: the control banks are captured only at valid
indices, written on the same edge as the valid bit, and a store secondary's
replay reads columns its own burst wrote. A load secondary's replay reads the
columns too, since the read is unconditional, but its gather consumes nothing
from the payload pin.

## Why this shape

**Metadata in LUTRAM, decoded fields in flops.** The metadata is nearly all
of the file's bits and the only part never decoded. A shallow, very wide
record is the natural asynchronous-read LUTRAM shape, with the read mux
replaced by the array's own address decode, so the metadata lives in
`prim_ram_mlab` instances and the scanned fields stay in flops. The control
reads are asynchronous and register into the same ranks, on the same cycles,
as an AND-OR mux would: a combinational element inside one cycle, not a
stage. The payload read leaves the unit unregistered on `pay_rd_data`;
`lsu_l1` steers it combinationally onto the array's payload pin, and
`l1_data_array`'s payload store captures it.

**Replicated control column, unreplicated payload.** A LUTRAM has one read
port and the control column has two readers that must both be served every
cycle. The payload columns have one reader, the drain replay; the entry-read
port serves the fill path and the primary's drain, and a chain primary is
always a load (§5.3), so its gather replay needs no payload.

**A link onto a releasing tail.** No input contract forbids a merging
allocate on the cycle its chain's tail is released: the scan reads committed
state, so it links onto that entry while the release clears it. The new
secondary is then pointed at by no valid entry and is its chain's head from
the next cycle. The file needs no special case for it. `lsu_l1` never
presents it: that release is a chain's last member's, on which
`pin_clr_valid_q` stands and holds the allocate; `chain_grew` covers merges
up to the drain's grant. Unchecked here: the testbench's sweep never drives
an allocate and a release of the same line on one cycle.

**The pin is elsewhere.** The chain pin is per-set state, an MSHR per-line
state; they share no index, width or update event, and the sim likewise keeps
the pin in `CacheTag`, not `MSHRFile`. `l1_pin_file` takes its commands from
the controller, which combines this unit's `erd_chained_q` / `drain_last_q`
with what it knows about installs.
