# Beat-Serialized Store Payload Bus (*neatly-narrowing-knot*)

**Status: ACTIVE.** User-approved 2026-08-10 on the plausibility assessment made against
the P27 two-slot recheck harvest (14,350 ALM composed, LSU ~33% of device).

## Motivation

A store's 1,024-bit payload travels today as a warp-constant wide bus through three
serial flop stations — the coalescer's working register (2 × 1,024 b of `lane_data_q`
behind a 1,024-ALUT seat-select 2:1), the controller's array command rank (1,024 b of
payload plus its client-vs-drain source mux), and the array's operand record — plus a
fourth copy into the MSHR metadata for chained store misses. Yet every consumer of that
payload is beat-cadenced: the array's select stage reads the record one 8-lane phase
group at a time, in ascending phase order, minimum one beat per phase, no early exit
(§5.3's normative walk). The wide transport exists only to bridge a schedule gap the
walk itself makes bridgeable at 256 bits per cycle.

Three shipped facts make the narrow bus schedule-sound:

1. **The fixed phased walk is just-in-time by construction.** The select stage reads
   record payload row `p` no earlier than cycle G+1+`p` (every earlier phase costs at
   least one beat). A one-row-per-cycle burst starting at the grant writes row `p` at
   the edge into G+1+`p` — exactly on time, with no per-beat handshake.
2. **The client trigger wire exists.** `attempt_retire = grant_hit || ms_alloc_valid`
   already marks the two cycles a client store's payload becomes consumable.
3. **The timing model is data-free** (it carries lane masks only), so the reshape lives
   below the sim's abstraction: no functional-model change, no realignment debt beyond
   the one registered divergence named below.

Arithmetic target (not a committed bracket — the standing estimate-vs-fit lesson
forbids one): roughly −1,000…−1,300 composed ALM across the coalescer's deleted data
mux/flops, the rank's deleted payload half, plus a discovered MSHR MLAB recovery
(below). The direction is down; a fit prices it.

## Design

### D1 — Client face (§5.3.3, §5.2.1): `cmd_data_q` → `cmd_wbeat_q` + `cmd_dtake`

- `lsu_coalescer` DELETES `cmd_data_q [LANES*WORD_W]` and `lane_data_q` (both slots'
  1,024-bit flop halves). The store words move to ONE `prim_ram_mlab` of
  {slot, beat} = 8 rows × `BEAT_LANES*WORD_W` = 256 b (13 MLABs). The unload's beat
  writes go to row {filling slot, `beat_cnt_q`} instead of flops. `lane_addr_q`, the
  election, `cmd_off_q`, and every other pin are UNTOUCHED — offsets stay wide.
- New output `cmd_wbeat_q [BEAT_LANES*WORD_W]`: the MLAB's asynchronous read of a
  REGISTERED address {`dsel_q`, `dptr_q`}. While a command is presented and until its
  grant, `dptr_q` = 0, so **beat 0 stands on the pin with the command** (the analogue
  of today's fields-held rule). The pin is the same signal class as the MSHR's
  metadata read legs: combinational LUTRAM read of a registered address, captured in
  the consumer's flops.
- New input `cmd_dtake` (COMBINATIONAL backward, one-cycle pulse): asserted by the
  cache when the presented client STORE wins its array grant, or when a chained store
  miss allocates (`ms_alloc_valid && store`). On the edge that ends the dtake cycle
  the coalescer latches `dsel_q <= senior_sel_q` and starts the burst:
  `dptr_q` walks 1, 2, 3 on the next three edges, then returns to 0.
  **`dsel_q` is latched at dtake, not read live** — the final retire hands the seat
  over at G+2, mid-burst, and a live `senior_sel_q` in the read address would switch
  the stream to the wrong slot. Input contract: at most one dtake per attempt, only
  for a store, never during an active burst (the one-scatter-in-flight rule and the
  client cadence both enforce the spacing; state it, don't re-derive it).
- Schedule delivered at the pin: payload beat `p` stands during cycle G+`p` (grant
  cycle = beat 0, from the standing pointer; the dtake-started walk covers 1–3).
- RETRY/bounce: no grant → no dtake → pointer never moves → beat 0 still stands for
  the re-presentation. Multi-group entries: each group's grant restreams rows 0–3;
  the rows are warp-constant across the entry.
- MLAB RDW discipline (wrapper contract: same-address same-cycle undefined,
  different-address defined): the standing read is always the senior slot while the
  unload writes the junior slot (different slot bit); in the freed-slot refill window
  the burst reads rows sequentially ≥2 cycles ahead of the refill's sequential
  overwrites. Both must be asserted in the retimed smoke TB (see Verification).

### D2 — Controller (`lsu_l1`): rank payload deleted, one beat pin out, dtake out

- The array command rank's payload half (1,024 flops) and its client-vs-`drain_meta`
  payload source mux are DELETED. The rank keeps offsets, mask, row, and controls.
- New output to the array: `cmd_payload_beat_q [256]` = a 2:1 between
  `cmd_wbeat_q` (client scatter) and a 4:1 slice of the drain payload (store-secondary
  drain), steered by the rank's op source and a scatter burst counter registered off
  the array grant (beat 0 presented on the grant cycle itself — both sources stand
  combinationally at counter 0). The one-write-through-in-flight rule guarantees no
  two scatters' bursts overlap, so ONE counter serves all scatter variants.
- `cmd_dtake` export: `grant_hit && store` (hit and write-around variants) OR
  `ms_alloc_valid && store` (chained store secondary). Both terms are flop-derived
  apart from the array's `cmd_stall` inside `grant_hit` — the same backward cone the
  rank's hold already consumes.
- MSHR alloc narrows: `alloc_meta_q` carries the CONTROL column only (mask 32 +
  offsets 224 + size 2 + signed 1 + tag 16 = 275 b, `META_CTL_W`). For a chained
  STORE secondary the payload follows as four column writes driven from
  `cmd_wbeat_q` over the four cycles after the allocate (new narrow write face:
  valid + beat index + 256 b data). Load allocates write nothing there (payload
  columns are don't-care). The client cadence spaces allocates ≥5 cycles apart, so a
  burst never spans two allocates; the MSHR targets its own registered last-allocate
  index.
- **Store-drain release moves from G+1 to G+3** (store drains only; load drains keep
  G+1). Reason: the drain's payload beats are read from the MSHR's LUTRAM during
  G..G+3, and a release at G+1 would make the entry reallocatable while its row is
  still being read — an intervening allocate's row write during G+2/G+3 is the
  wrapper's undefined RDW corner. The candidate meta-read index must stay on the
  taken entry through G+3. This is a REGISTERED DIVERGENCE (below).

### D3 — MSHR (`l1_mshr`): metadata columns, and the erd-bank recovery

- The metadata plane restructures from one opaque 1,299-b row per bank into columns:
  a 275-b CONTROL column and four 256-b PAYLOAD columns. Write side: control at the
  allocate (as today), payload columns on the new beat write face (store secondaries
  only). Read side: `drain_meta_q` reassembles {payload, control}; the drain bank is
  therefore 14 + 4×13 = 66 MLABs.
- **The erd bank drops its payload columns entirely: 65 → 14 MLABs.** The erd port
  serves the fill FSM and the PRIMARY drain replay, and a primary is always a LOAD
  (store misses either write around — no allocate — or chain as secondaries), so a
  GATHER that ignores payload is the only consumer. **Verify this from the RTL before
  building it** — enumerate every `erd_meta_q` field consumer in `lsu_l1`; if any
  reads the payload slice, keep the erd bank full and record the finding instead.
- MLAB ledger (derived budgets, gates at the probes): MSHR 130 → **80**
  (66 drain + 14 erd, −500 memory ALM); coalescer 0 → **13**; write ring 58
  unchanged. Composed: 188 → **151** MLABs, `alm_memory` 1,880 → **1,510**.
  M10K budgets unchanged everywhere (85 composed).

### D4 — Data array (`l1_data_array`): the record fills by rows

- `cmd_payload_q [1,024]` → `cmd_payload_beat_q [256]`. The operand record's payload
  becomes four 256-b rows written at the edges into G+1..G+4 by an internal burst
  counter started at the grant, row `p` taken from the pin during cycle G+`p`.
  INPUT CONTRACT (producer owns it): the pin carries scatter payload beat `p` during
  cycle G+`p`; don't-care for GATHER and FILL.
- Nothing else moves: the select stage's BEATS:1 read of the record, the walk, the
  grant rule, the tap, and the early-regrant overlap are all untouched. The overlap
  stays sound because the successor's row-0 write (edge into G′+1, G′ ≥ G+N) lands
  after the retiring operation's last select read (during G+N), exactly as today's
  whole-record reload does.

### Registered divergence (small-divergence policy — flagged, not silent)

- **K5 (new): a STORE-secondary chain drain's entry release moves to grant+3**
  (loads unchanged at grant+1), delaying the successor chain member's candidacy by
  up to 2 cycles at the walk floor. Store chains only; hits, write-arounds, and all
  load paths are cycle-identical. The sim realignment folds this row in with the
  standing L1 table at convergence. If the user prefers, the alternative is a
  2-cycle reallocation-cooldown on the released index (no cadence cost, one shadow
  register + compare in the allocate's free-pick) — recorded as the named remedy if
  K5's cost ever shows in a measurement.

**Post-review disposition: K5 was REVERTED before commit, and the divergence list is
empty.** The consolidation review proved the same-{index, column} coincidence D2 feared
cannot occur, because the payload plane is per-entry-indexed COLUMN banks rather than one
row per entry: a replay at cycle *t* reads column *t*−G, while any reallocation's write at
allocate cycle *A* targets column *t*−*A*−1, so the write column strictly trails the read
column for every *A* ≥ G+1. Equality would require *A* = G−1 — an allocate into an entry
still valid at its own drain's grant, which the file never offers — so the entry release
stays UNIFORM at grant+1 for loads and stores alike, cycle-identical to the timing model.

### Pre-registered timing watch items (for the probe harvests)

1. The new longest data leg: coalescer MLAB async read → `lsu_l1` 2:1 →
   array record row flop (two module boundaries on a LUTRAM read leg).
2. The `cmd_dtake` backward cone: array `cmd_stall` → `grant_hit` → coalescer
   pointer enable (narrow endpoint, but three boundaries).
3. The drain payload slice leg: MSHR LUTRAM read → 4:1 slice → 2:1 → record row.

## Phases

1. **RTL + spec** (implementation agent): `lsu_coalescer.sv`, `lsu_l1.sv`,
   `l1_mshr.sv`, `l1_data_array.sv`, cluster wiring; spec §5.2.1 / §5.3.1 / §5.3.3 /
   §5.3 port model in place; `rtl_arch.md`; `fpga_resource_budget.md` MLAB ledger.
   Headers carry the new contracts in the house style (present-tense, no plan refs).
2. **Smoke-TB retime** (test-author agent): `tb_lsu_coalescer` (cache stand-in
   consumes the beat bus, drives dtake; adds the refill-overlap and
   seat-handover-mid-burst cases), `tb_lsu_l1` (stub faces retimed; store-drain
   release timeline pin updated to G+3), `tb_l1_mshr` (column writes),
   `tb_l1_data_array` (beat pin), `tb_l1_cluster` / `tb_lsu_cluster` (end-to-end
   data correctness; the four pinned latencies must pass UNCHANGED). Both
   `--x-assign` modes. Window-open scope: smoke retime only, no new directed suites.
3. **Tier 1** (validation agent): L0 lint at every registered shape, yosys parse
   smokes, all smoke TBs both x-modes, `no_plan_refs_lint`, full `check` target.
4. **Consolidation review** over the full diff range.
5. **Tier 2**: probe harness updates for every changed port (P18, P20, P22, P23,
   P25, P27), expected.json budget pre-registrations per D3, submit P20 + P25 + P27
   this session (P18/P22/P23 queued as SYNTH-PENDING).
6. **Closeout**: UNTESTED.md (SYNTH-PENDING entries + K5 in the divergence list),
   `project_status.md`, Test-Yield Log entry for the TB retime pass.
