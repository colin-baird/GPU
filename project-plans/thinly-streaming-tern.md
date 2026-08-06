# Quarter-line narrowing of the L1 miss/write data plane (`thinly-streaming-tern`)

**Status: DRAFT — pending user review. Nothing below is decided until the
Decision Points section is resolved.**

**Thesis.** The L1's lane side and its external-memory side are both already
beat-serialized at 256 bits (8 lanes × 32 b = one Avalon beat = one quarter
line). Only the layer in between — fill capture, miss buffering, write-through
staging — inflates to full 1,024-bit lines, and that layer is where ~15 K of
the L1's flops live. This plan narrows that layer to quarter-line beats:
**fills stream from the Avalon pins into the bank array without ever existing
at full width; miss drains replay through the existing GATHER path with the
banks as the data source; write-throughs are staged as the compose rank's own
per-beat products instead of a re-read full line.** Projected saving ≈ 3.5–5 K
ALM of the current 16.6 K L1 total, at a cost of ~7 M10K for the fill skid
(geometry estimates — the re-fit rounds confirm), plus the deletion of the
LINE_READ second grant, which both
simplifies the `lsu_l1` controller this plan precedes and retires a registered
divergence. Machine cadence is one memory op per BEATS = 4 cycles (spec §5.1),
so a beat-serial miss/write plane costs no throughput.

**Why now (sequencing argument).** Step 4 (`lsu_l1` controller) orchestrates
exactly the paths this reshapes: the fill install, the primary/secondary drain,
and the write-through enqueue. Building the controller against the
buffer-extraction architecture and narrowing later would rebuild the
controller's core sequencing. The `l1_mshr` exploration window is still open
(UNTESTED), and sim realignment is already deferred to controller convergence,
so the divergence-ledger changes fold into the one realignment already owed.

## Measured basis: where full-line width lives today

A fill line is stored at full or near-full width **five times** between the
pins and the banks; the write path stores it three more:

| Structure | Module | FF | Fate under this plan |
|---|---|---|---|
| `rd_asm_q` (beats 0–2 accumulate) | `mem_bus_wrapper` | 768 | deleted |
| `resp_data_q` (assembled-line output reg) | `mem_bus_wrapper` | 1,024 | narrowed to 256 b |
| `fill_data_q` (presentation re-registration) | `lsu_mem_if` | 1,024 | narrowed to 256 b |
| `fline_q` ×4 (per-MSHR fill buffers) | `l1_mshr` | 4,096 | deleted |
| `erd_line_q` (entry-read line output) | `l1_mshr` | 1,024 | deleted (port keeps meta only) |
| `fill_line_q` (FILL extraction source) | `l1_data_array` | 1,024 | deleted |
| WRITE_Q (`fifo_reg` 4 × {addr + line}) | `lsu_mem_if` | ≈ 4,204 | re-recorded per D2 |
| `req_wdata_q` (write-request slot) | `lsu_mem_if` | 1,024 | narrowed to 256 b (head-hold) |
| `cmd_wdata_q` (burst data reg) | `mem_bus_wrapper` | 1,024 | narrowed to 256 b |

Fill side ≈ 9.0 K FF → ≈ 0.6 K FF + one 16-beat M10K skid (~7 M10K, ~100–200
ALM of FIFO control).
Write side per D2(b) ≈ 6.3 K FF → ≈ 5.2 K, plus the LINE_READ grant and its
controller sequencing deleted. At the fit-observed ~2 FF/ALM, total ≈ 3–4.5 K
ALM. These are geometry estimates; the re-fit rounds are the verdict.

## Part A — fill side: stream beats into the banks

**Transport presentation becomes beat-granular.** `mem_bus_wrapper` deletes
`rd_asm_q` and presents each accepted `readdatavalid` beat as
`{resp_beat_valid, id, beat_idx[1:0], data[255:0]}`; `lsu_mem_if` forwards it
one register later as `fill_beat_*_q` (same single-presentation, cannot-stall
contract as today, now 4 presentations per line, beats in order per §5.6.1
in-order returns). The response-metadata queue and id handling are unchanged —
reassembly was already beat-counting against the queue head; only the
accumulation register disappears.

**`l1_mshr` loses its data plane.** `fline_q`, the fill capture, and
`erd_line_q` are deleted. The entry-read port returns metadata only.
`fill_ready_q[e]` (the §5.3.4 receipt) now sets on the **last beat** of a
matching in-range id. Everything else — allocation, chaining, derived head,
drain candidate, the pin file — is untouched.

**Install goes through a staging FIFO into the array's write port; beat runs
are atomic and priority acts only at grant boundaries.** A fill never preempts
a scatter mid-run — preempting the compose pipeline would corrupt three stages
of in-flight state to save ~3 cycles on a ~100-cycle miss. Fill beats arriving
mid-scatter accumulate in the skid FIFO, since `readdatavalid` cannot be
backpressured. At the next grant boundary a staged fill wins over any waiting
store hit — this is §5.3.1's FILL > secondary drain > HIT priority enforced at
the data-array port, not a new rule; blocked store hits take their existing
coalescer-retry path, and the blocking is bounded to one op slot (BEATS
cycles) per staged line.

*Sizing — the deferred-fill window sets the depth, not the beat schedule.*
Under prompt installs, back-to-back returns at the transport's maximum rate
(one line per LINE_BEATS cycles) peak at 6 staged beats. But a **deferred
fill** — one whose target set is pinned (§5.3.3) — parks at the head of the
in-order skid for up to an ack round trip while up to 3 more fills (12 beats)
arrive behind it. The skid is therefore sized at the **structural ceiling: 16
beats = 4 lines**, which cannot be exceeded because only `NUM_MSHRS` = 4 L1
read ids exist. Head-of-line blocking is accepted: fills behind a deferred
head wait; this is deadlock-free (the ack drain is unconditional per §5.3.3,
and chain/primary drains need none of the blocked fills' resources), and it
adds one rare-case registered divergence — the sim installs deferred fills out
of order across MSHRs, the RTL serializes installs behind a deferred head. At
16 × ~260 b the skid maps to M10K via the existing `rtl/common/fifo_ram` +
`prim_ram_sdp` (~7 blocks; see D3) — in FF it would cost 4,096 flops, handing
back the `fline_q` win.

**Install/drain atomicity is replaced by pinning (spec §5.3.1 change).** In
the sim, fill extraction is atomic with install — port occupancy is the
atomicity ("no competing tag install can occur while the network is
occupied"). Streaming splits install and primary drain into separate port
ops, and the chain pin as specified is set only for a *non-empty* chain: a
chainless primary would install unpinned, and a second staged fill for a
different line in the same set could win the very next boundary (FILL > drain
priority makes this the likely outcome, not a corner) and evict the line
before its own drain reads it — with `fline_q` deleted, the data would be
gone. The fix: **every install sets the pin; it clears when the primary and
its chain have fully drained** — equivalently, the primary is the first
member of its own chain. This reuses the existing pin/deferral machinery
verbatim (`LINE_PINNED` allocation stalls, §5.3.3 fill deferral) and is a
§5.3.1 redefinition shipped with step 2. The pin thereby becomes load-bearing
for **data correctness**, not just ordering — a first-class SVA target at
ladder rebuild.

**Primary MSHR release moves from install to drain completion.** The
primary's metadata is what the drain replay gathers with, so the entry can no
longer free on the cycle its fill installs (the current `l1_mshr` contract);
it frees when its drain completes, like a secondary. MSHR occupancy grows by
a few cycles per miss (a slightly wider `MSHR_FULL` window) — ledger entry.

**`OP_FILL` becomes install-only, beat-sourced, and (per D4) rides the
scatter's write window.** The op keeps its command-port slot shape (one grant,
BEATS-cycle occupancy) but writes 8 banks per beat from the staging FIFO
instead of extracting anything: `fill_line_q`, the `bg_fill_q`/`line_src`
extraction mux, and FILL's use of the 1,024 b command payload are all deleted.
`payload_q` remains SCATTER-only. Scheduling the install writes at
G+3..G+BEATS+2 — the same cycles a scatter writes — makes a fill "a store
whose data comes from memory": store→fill handoff becomes free like
store→store (one write per cycle on the port, no collision by construction),
and the grant rule's fill-specific turnaround term is **deleted**. The cost
moves to the read side: a same-row reader behind a fill now waits the same 3
cycles as behind a store — and that reader is precisely the primary-drain
GATHER, already priced into the ledger estimate below. The alternative
(writing early at G..G+3, option D4(ii)) drains the skid ~3 cycles sooner but
keeps the fill-vs-scatter-tail collision and its special-case turnaround
term.

**Drains replay as GATHERs.** Primary and secondary miss drains read the banks
through the ordinary GATHER path (lane pattern from MSHR metadata — it is
already there; that is what META holds). The tag verdict flips to HIT only
after install completes, and the controller sequences install-before-drain, so
a partially-installed line is never gatherable. FILL-as-delivery disappears as
a concept; the FILL/GATHER arbitration cases in the controller collapse.

## Part B — write side: the §5.3.2 fork, resolved by tapping the compose rank

Every write-through enqueue arm in §5.3.2 — store hit, store-miss fill
completion, store-secondary drain — corresponds to exactly **one SCATTER pass
through the array**, and the compose rank already produces, per beat, the
composed bytes and byte-enables it hands the bank write port. Tapping those
products into the write queue makes write-through staging free: no LINE_READ
second grant, no full-line re-read, and the single-enqueue-port arbitration is
preserved structurally (whichever op won the array grant is the op whose
products enqueue).

Options for the queue record and the external burst:

- **(a) Status quo.** Keep LINE_READ full-line staging; decide nothing now.
  Rejected by this plan's thesis but listed for completeness.
- **(b) Uniform masked burst (recommended).** WRITE_Q entry =
  {line addr, 4 × (256 b data + 32 b BE)} ≈ 1,152 b + addr; the wrapper still
  issues one 4-beat burst per store with per-beat `avl_byteenable` (untouched
  beats fully masked). `req_wdata_q`/`cmd_wdata_q` shrink to one beat via
  head-hold (pop at last accepted beat). Functionally invisible vs the sim's
  full-line write (untouched bytes equal memory content given in-order drain
  and in-order acks; re-writing a predecessor's bytes is idempotent under the
  same ordering), bandwidth-identical (4 beats either way), ack discipline
  unchanged (one ack per store at final-beat acceptance) — **zero new
  divergence, and the LINE_READ divergence is retired.** Queue grows ~130 b/
  entry for the BE storage; the net write-side FF delta is still negative and
  the controller/array simplification is the real prize.
- **(c) Touched-run bursts (deferred lever).** Enqueue only touched quarters
  and issue variable-`burstcount` runs — single-word stores become 1-beat
  bursts (4× external write bandwidth for scattered stores). Adds burst
  framing complexity and a favorable-but-real bandwidth divergence vs the
  sim's fixed 4-beat charge. Not proposed now; recorded as a post-realignment
  lever on top of (b).

**Spike S1 (gates Part B):** confirm in the Cyclone V TRM (cv_5v4 ch.12, the
f2h_sdram chapter the §5.6.1 attach was sourced from) that per-beat
`byteenable` — including an all-zero beat inside a burst — is legal on the
f2h_sdram slave. If all-zero beats are not supported, fallback is (c)'s
per-run framing with (b)'s record; the plan flags that to the user before
proceeding rather than silently switching.

## Decision points (user)

- **D1 — adopt Part A** (fill streaming, drains replay as GATHERs).
- **D2 — write-side option**: (a) defer / (b) uniform masked burst,
  recommended / (c) touched-run bursts. Recommendation: **(b)** now, (c)
  logged as a future lever. **RESOLVED 2026-08-06: superseded by Part B′ in
  `neatly-detouring-dunlin.md`** — write-around was measured a win
  (`briefly-bypassing-bittern.md` results) and adopted; the write side now
  additionally deletes the pin file's write-ack half and the transport's ack
  apparatus, and adds the read-ordering screen and the compose-only SCATTER
  variant. Part A is unchanged and independent.
- **D3 — skid FIFO mapping** (depth 16 is structural, not negotiable): M10K
  via the existing `fifo_ram` + `prim_ram_sdp` at 16 × ~260 b ≈ **7 M10K**,
  zero new wrapper collateral, budget at 38% of 557 blocks (recommended) / an
  MLAB-mapped wrapper (~14 MLABs ≈ 140 ALM, but a new `rtl/prim/` wrapper
  with the full four-artifact obligation and handbook-sourced read-during-
  write semantics) / FF rejected (4,096 flops = the deleted `fline_q`).
- **D4 — fill install write window**: (i) ride the scatter's compose write
  window at G+3..G+BEATS+2 — uniform port timing, fill turnaround term
  deleted, fills and stores share one RDW rule (recommended) / (ii) write
  early at G..G+3 — ~2 fewer skid entries but the fill-vs-scatter-tail
  collision and its special-case turnaround term survive.
- **S1** is a fact check, not a decision, but its failure path (fallback to
  per-run framing) comes back to the user.

## What does not change

The 128-byte cache line, the tag array, the pin file, the bank array
primitives, coalescing, the MSHR's allocation/chain/drain-candidate logic and
META (its trim is a separate, already-logged step-4 lever), the SCATTER
command payload (1,024 b lane data — narrowing it is an LSU-front/stage-3
question, noted as a possible later lever, out of scope here), and the **C++
simulator, entirely** — this is an RTL-only reshape; all cycle-level effects
land in the divergence ledger and realign once at controller convergence, as
already owed.

## Flagged interactions

- **§5.3.4 copy engine.** The second read requester consumes the same fill
  presentation, so its contract becomes beat-granular too. No copy-engine RTL
  exists yet — this is a spec-note change only, and beat delivery suits SMEM's
  32-bit banks fine.
- **Reopened stage-1 collateral.** `lsu_mem_if`/`mem_bus_wrapper` are settled
  units with authored collateral (directed suites, SVA, 14 mutation arms).
  Changing the presentation boundary reopens them: the collateral update is a
  named deliverable, not a casualty, and gets a Test-Yield Log entry. L2
  replay traces for the memory boundary are invalidated by the schema change;
  recapture waits for the sim realignment (already deferred), and the units
  carry UNTESTED entries meanwhile, per the settle-first policy.
- **Thin-margin re-fits.** P20 closed at +0.058 and P17 at +0.567; both units
  shrink here, so the re-fit rounds double as the owed margin re-checks.

## Divergence ledger changes (register at landing, realign at convergence)

- **Retired:** the store path's LINE_READ second grant (write-through staging
  array occupancy).
- **Added:** miss delivery is install-then-GATHER-replay — primary-drain data
  lands ≈ +6–9 cycles later than the current FILL-extracts-during-install
  shape (install beats + same-row turnaround + gather pipeline), against a
  ~100+-cycle DRAM round trip on a 1-op/4-cycle machine. Secondary drains
  change data source (banks, not buffer) with approximately unchanged cost.
- **Added:** deferred-fill install serialization — the sim installs ready
  fills in any order across MSHRs; the RTL's in-order skid serializes installs
  behind a deferred head (rare: requires two outstanding misses mapping to one
  set with an overlapping pin).
- **Added:** primary MSHR release at drain completion rather than install —
  MSHR occupancy +≈(BEATS+arb) cycles per miss; pin duration likewise extends
  from install-only to install-through-drain under the §5.3.1 redefinition.
- **Reshaped:** the 3-cycle turnaround divergence — under D4(i) the
  fill-behind-store arm retires (uniform write window) and the same-row-reader
  arm generalizes to "behind any writer, store or fill"; net cycle effect on
  real traffic is a wash and lands in the same realignment.
- **Unchanged:** all other registered divergences (result at BEATS+3,
  ack-at-acceptance, entry-read +1, drain-candidate +1).

## Deliverables and sequence

Gates per the standing RTL rules: L0 everywhere per commit, smoke TBs updated
in the same changeset, surviving collateral keeps running; fit rounds are
tier-2 submit-and-poll against the existing probes; no per-round consolidation
review — one review over the whole arc at close.

1. **S1 spike** (orchestrator, small): TRM byteenable check. Blocks step 3
   only.
2. **Fill-side reshape** (implement agent, opus): `mem_bus_wrapper` beat
   presentation, `lsu_mem_if` forwarding, `l1_mshr` data-plane deletion,
   staging FIFO, `l1_data_array` OP_FILL install-only. One changeset; spec
   §5.3.1/§5.3.4/§5.6.1 notes in the same commit.
3. **Write-side reshape per D2** (implement agent, opus): compose-rank tap,
   WRITE_Q record change, head-hold, wrapper per-beat byteenable, LINE_READ
   op deletion from `l1_data_array`. Spec §5.3.2 rewrite in the same commit.
4. **Re-fit rounds** on the touched probes — `l1_mshr` (P20 series),
   `lsu_mem_if` cluster (P17 series), `l1_data_array` (P18 series, −2.0 floor
   holds as the assertion). Expected: material ALM drops, no slack
   regressions; any regression escalates per the standing rule rather than
   iterating past two attempts.
5. **Collateral update pass** for the reopened stage-1 units (test-author,
   opus) + Test-Yield entries.
6. **Close:** consolidation review over the full range; budget ledger rows
   updated (estimate → fit-confirmed deltas); `rtl_arch.md`; UNTESTED and
   divergence ledger updates; memory file; then **stage-2 step 4 (`lsu_l1`
   controller) proceeds against the narrowed architecture**, with its open-
   question list shortened by the two items this plan resolves (LINE_READ
   fork, fill-buffer drain source).

## Exit criteria

All touched units L0-green with updated smoke TBs; re-fit verdicts harvested
with the P18 floor and P17/P20 gates holding; §5.3.1/§5.3.2/§5.3.4/§5.6.1
notes current; divergence ledger updated; consolidation review run; the
step-4 dispatch unblocked.
